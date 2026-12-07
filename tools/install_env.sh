#!/usr/bin/env bash
# Install the tested Python 3.10 Linux environment into a new prefix.
set -eu
prefix=$(realpath -m "${1:?provide a new venv path}")
if [[ -e "$prefix" ]]; then echo "Environment path already exists: $prefix" >&2; exit 2; fi
here=$(cd "$(dirname "$0")/.." && pwd -P)
python3.10 -m venv "$prefix"
p="$prefix/bin/python"
"$p" -m pip install --upgrade pip
"$p" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$p" -m pip install -r "$here/requirements-ubuntu.lock"
"$p" -m pip check
"$p" -c "import torch; print(torch.__version__,torch.cuda.get_device_name(0),torch.ones(2,device='cuda').sum().item())"
