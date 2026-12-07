#!/usr/bin/env bash
set -eu
export PATH="$HOME/.npm-global/bin:$HOME/.local/bin:$PATH"
printf '\n=== Host ===\n'
hostname
uname -sr
printf '\n=== CPU and RAM ===\n'
lscpu | grep -E 'Model name:|^CPU\(s\):' || true
free -h
printf '\n=== Storage ===\n'
df -h "$HOME"
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS
printf '\n=== GPU ===\n'
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
else
  printf 'nvidia-smi unavailable in this SSH environment\n'
fi
printf '\n=== Tooling ===\n'
for tool in git node python3 codex; do
  command -v "$tool" || true
done
if command -v python3 >/dev/null; then
  python3 --version
  python3 -c 'import importlib.util; print("PyTorch installed in default Python:", importlib.util.find_spec("torch") is not None)' || true
fi
if command -v codex >/dev/null; then
  codex --version
  codex login status || true
fi
