import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train import scan_log  # noqa: E402


def test_scan_log_reads_last_step_peak_memory_and_oom():
    lines = [
        "Training:   2%|1  | 50/3000 [00:40<39:00,  1.3step/s]INFO step:50 loss:0.5 mem_gb:4.21\n",
        "Training:   3%|2  | 100/3000 [01:20<39:00,  1.3step/s]INFO step:100 loss:0.4 mem_gb:4.34\n",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB\n",
    ]
    info = scan_log(lines)
    assert info == {"last_step": 100, "peak_gpu_mem_gb": 4.34, "oom": True}


def test_scan_log_empty():
    assert scan_log([]) == {"last_step": 0, "peak_gpu_mem_gb": None, "oom": False}
