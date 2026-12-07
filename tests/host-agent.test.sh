#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
export HOME="$tmp/home"
mkdir -p "$HOME" "$tmp/bin" "$tmp/seed"
export PATH="$tmp/bin:$PATH"
# Git Bash lacks these Linux tools. Shim them only for this mock test; actual
# Linux flock serialization and process-group cancellation need a live host.
if ! command -v flock >/dev/null; then
  printf '#!/usr/bin/env bash\nexit 0\n' > "$tmp/bin/flock"
  chmod +x "$tmp/bin/flock"
fi
if ! command -v setsid >/dev/null; then
  printf '#!/usr/bin/env bash\nexec "$@"\n' > "$tmp/bin/setsid"
  chmod +x "$tmp/bin/setsid"
fi
cat > "$tmp/bin/codex" <<'MOCK'
#!/usr/bin/env bash
set -eu
work= final=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cd) work=$2; shift 2 ;;
    --output-last-message) final=$2; shift 2 ;;
    *) shift ;;
  esac
done
cat > "$final.prompt"
printf '%s\n' "$final" > "$final.path"
if [[ ${FAKE_CODEX_FAIL:-0} = 1 ]]; then echo 'Simulated failure' >&2; exit 7; fi
printf 'changed source\n' > "$work/source-change.txt"
mkdir -p "$work/data"
printf 'not source\n' > "$work/data/weights.pt"
printf 'Fake task completed\n' > "$final"
printf '{"type":"turn.completed"}\n'
MOCK
chmod +x "$tmp/bin/codex"
git init -q "$tmp/seed"
git -C "$tmp/seed" config core.autocrlf false
printf 'data/\n' > "$tmp/seed/.gitignore"
git -C "$tmp/seed" add .gitignore
git -C "$tmp/seed" -c user.name=Test -c user.email=test@local.invalid commit -qm Initial
sha=$(git -C "$tmp/seed" rev-parse HEAD)
root="$tmp/host"
mkdir -p "$root/bin"
cp "$project/tools/host-agent.sh" "$root/bin/host-agent.sh"
runner="$root/bin/host-agent.sh"
ln -s "$root" "$tmp/host-alias" 2>/dev/null || true
submit_root="$root"
if [[ -d "$tmp/host-alias" ]]; then
  submit_root="$tmp/host-alias"
  bash "$runner" setup "$tmp/host-alias"
else
  bash "$runner" setup "$root"
fi
git -C "$tmp/seed" push -q "$root/repo.git" HEAD:refs/heads/codex/input/test
prompt='Inspect this literal text: $(touch /this-must-not-execute); "quotes" and spaces.'
printf '%s\n' "$prompt" | bash "$runner" submit "$submit_root" task-ok "$sha"
wait_done() {
  local task=$1
  for ((i=0; i<100; i++)); do
    if [[ -f "$root/runs/$task/exit-code" ]]; then
      [[ $(cat "$root/runs/$task/state") =~ ^(succeeded|failed)$ ]] && return
    fi
    sleep 0.1
  done
  cat "$root/runs/$task/launcher.log"
  echo "Timed out: $task" >&2
  exit 1
}
wait_done task-ok
[[ $(cat "$root/runs/task-ok/state") = succeeded ]]
[[ $(cat "$root/runs/task-ok/final.md.prompt") = "$prompt" ]]
[[ $(cat "$root/runs/task-ok/final.md.path") = "$(cd "$root" && pwd -P)/runs/task-ok/final.md" ]]
bash "$runner" status "$root" task-ok | grep -q 'Fake task completed'
bash "$runner" logs "$root" task-ok | grep -q 'turn.completed'
if printf 'duplicate' | bash "$runner" submit "$root" task-ok "$sha" 2>/dev/null; then
  echo 'Duplicate task was incorrectly accepted' >&2; exit 1
fi
bash "$runner" publish "$root" task-ok
git -C "$tmp/seed" fetch -q "$root/repo.git" refs/heads/codex/task-ok:refs/remotes/test/task-ok
git -C "$tmp/seed" cat-file -e refs/remotes/test/task-ok:source-change.txt
if git -C "$tmp/seed" cat-file -e refs/remotes/test/task-ok:data/weights.pt 2>/dev/null; then
  echo 'Data was incorrectly committed' >&2; exit 1
fi
export FAKE_CODEX_FAIL=1
printf 'fail' | bash "$runner" submit "$root" task-fail "$sha"
wait_done task-fail
[[ $(cat "$root/runs/task-fail/state") = failed ]]
[[ $(cat "$root/runs/task-fail/exit-code") = 7 ]]
if bash "$runner" publish "$root" task-fail 2>/dev/null; then
  echo 'Failed task was incorrectly published' >&2; exit 1
fi
if printf x | bash "$runner" submit "$root" '../bad' "$sha" 2>/dev/null; then
  echo 'Invalid task ID was incorrectly accepted' >&2; exit 1
fi
printf 'PASS: detached tasks, literal prompts, statuses, failures, and Git publication\n'
printf 'Temporary test files retained at %s\n' "$tmp"
