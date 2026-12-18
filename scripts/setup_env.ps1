# Reproduce the environment on Windows (PowerShell). Requires Miniconda/Anaconda on PATH.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
conda create -y -p ./.venv python=3.12
$py = ".\.venv\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
& $py -c "import torch, lerobot; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'lerobot', lerobot.__version__)"
