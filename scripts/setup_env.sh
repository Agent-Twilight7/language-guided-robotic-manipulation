#!/usr/bin/env bash
# Reproduce the environment (Linux / macOS / Git Bash on Windows). Requires conda (or use python3.12 -m venv).
set -euo pipefail
cd "$(dirname "$0")/.."
conda create -y -p ./.venv python=3.12
if [ -x ./.venv/bin/python ]; then PY=./.venv/bin/python; else PY=./.venv/python.exe; fi
"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install -r requirements.txt
"$PY" -c "import torch, lerobot; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'lerobot', lerobot.__version__)"
