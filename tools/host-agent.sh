#!/usr/bin/env bash
# Invoked through SSH; no shared-folder queue or API credentials are required.
set -euo pipefail
export PATH="$HOME/.npm-global/bin:$HOME/.local/bin:$PATH"
action=${1:?action required}
root=${2:?absolute host project root required}
[[ "$root" = /* && "$root" != / ]] || { echo 'Invalid root' >&2; exit 2; }
# Codex opens output paths securely; resolve symlinked home project folders
# before constructing worktree and last-message paths.
root=$(cd "$root" && pwd -P)

if [[ "$action" = setup ]]; then
  for tool in git codex flock setsid; do
    command -v "$tool" >/dev/null || { printf 'Missing required tool: %s\n' "$tool" >&2; exit 1; }
  done
  mkdir -p "$root/runs" "$root/worktrees" "$root/artifacts"
  if [[ ! -e "$root/repo.git" ]]; then
    git init --bare "$root/repo.git"
  fi
  [[ "$(git --git-dir="$root/repo.git" rev-parse --is-bare-repository)" = true ]]
  printf 'Ready: %s\n' "$root"
  exit 0
fi

task=${3:?task id required}
[[ "$task" =~ ^[a-z0-9][a-z0-9-]{0,63}$ ]] || { echo 'Invalid task id' >&2; exit 2; }
run="$root/runs/$task"
work="$root/worktrees/$task"
branch="codex/$task"
state() { printf '%s\n' "$1" > "$run/state.next"; mv "$run/state.next" "$run/state"; }

case "$action" in
  submit)
    sha=${4:?base commit required}
    [[ "$sha" =~ ^[0-9a-f]{40,64}$ ]] || exit 2
    git --git-dir="$root/repo.git" cat-file -e "$sha^{commit}"
    mkdir "$run" # Refuse duplicate task IDs, even after failure.
    cat > "$run/prompt.txt"
    [[ -s "$run/prompt.txt" ]] || { state failed; echo 'Empty prompt' >&2; exit 2; }
    printf '%s\n' "$sha" > "$run/base-sha"
    state queued
    nohup setsid bash "$root/bin/host-agent.sh" execute "$root" "$task" "$sha" \
      > "$run/launcher.log" 2>&1 < /dev/null &
    printf 'Queued %s (launcher PID %s)\n' "$task" "$!"
    ;;
  execute)
    sha=${4:?base commit required}
    printf '%s\n' "$$" > "$run/pid"
    trap 'rc=$?; if [[ ! -f "$run/exit-code" ]]; then printf "%s\n" "$rc" > "$run/exit-code"; state failed; fi' EXIT
    trap 'exit 143' TERM
    exec 9> "$root/agent.lock"
    flock 9 # One agent at a time initially; protects the single GPU too.
    state running
    git --git-dir="$root/repo.git" worktree add -b "$branch" "$work" "$sha"
    set +e
    codex --ask-for-approval never exec --sandbox workspace-write --json \
      --cd "$work" --output-last-message "$run/final.md" - \
      < "$run/prompt.txt" > "$run/events.jsonl" 2> "$run/stderr.log"
    rc=$?
    set -e
    printf '%s\n' "$rc" > "$run/exit-code"
    if [[ "$rc" = 0 ]]; then state succeeded; else state failed; fi
    ;;
  status)
    printf 'Task: %s\nState: ' "$task"
    cat "$run/state"
    if [[ -f "$run/pid" ]]; then
      pid=$(cat "$run/pid")
      printf 'Runner PID: %s\n' "$pid"
      if [[ "$(cat "$run/state")" =~ ^(queued|running)$ ]] && ! kill -0 "$pid" 2>/dev/null; then
        printf 'Runner is no longer alive; state is stale. Inspect launcher.log.\n'
      fi
    fi
    if [[ -f "$run/exit-code" ]]; then printf 'Exit code: '; cat "$run/exit-code"; fi
    if [[ -f "$run/final.md" ]]; then printf '\n'; cat "$run/final.md"; fi
    ;;
  logs)
    for file in launcher.log stderr.log events.jsonl; do
      if [[ -f "$run/$file" ]]; then printf '\n=== %s ===\n' "$file"; tail -n 40 "$run/$file"; fi
    done
    ;;
  diff)
    git -C "$work" status --short
    git -C "$work" diff HEAD
    printf '\nUntracked files (inspect before publishing):\n'
    git -C "$work" ls-files --others --exclude-standard
    ;;
  publish)
    [[ "$(cat "$run/state")" = succeeded ]] || { echo 'Task has not succeeded' >&2; exit 2; }
    [[ "$(git -C "$work" branch --show-current)" = "$branch" ]] || exit 2
    git -C "$work" add -A
    if ! git -C "$work" diff --cached --quiet; then
      git -C "$work" -c user.name='Codex Host Agent' -c user.email='codex-host@local.invalid' \
        commit -m "Complete host task: $task"
    fi
    git -C "$work" rev-parse HEAD
    ;;
  cancel)
    [[ "$(cat "$run/state")" =~ ^(queued|running)$ ]] || { echo 'Task is not active' >&2; exit 2; }
    pid=$(cat "$run/pid")
    [[ "$pid" =~ ^[0-9]+$ && "$pid" -gt 1 ]] || exit 2
    args=$(ps -p "$pid" -o args=)
    [[ "$args" = *host-agent.sh*execute*"$task"* ]] || { echo 'PID no longer matches task' >&2; exit 2; }
    kill -TERM -- "-$pid"
    ;;
  *) echo 'Unknown action' >&2; exit 2 ;;
esac
