"""Small shared helpers: logging, seeding, environment info, JSON I/O."""

from __future__ import annotations

import json
import logging
import platform
import random
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The dataset's camera names differ from the names the pretrained SmolVLA checkpoint expects
# (camera1/camera2/camera3). This mapping is passed to LeRobot as `rename_map`, for training and eval.
RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}


def resolve_model_path(model: str) -> str:
    """Return a local directory for a Hub model id (downloading it to the HF cache if needed).

    LeRobot 0.7.1 stores `pretrained_path` as a `pathlib.Path`; on Windows that turns
    "lerobot/smolvla_base" into "lerobot\\smolvla_base", which the Hub rejects. Passing the
    local snapshot directory avoids this without patching LeRobot. Local paths pass through.
    """
    if Path(model).is_dir():
        return Path(model).resolve().as_posix()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model)).as_posix()


def dataset_root(repo_id: str) -> str | None:
    """Local snapshot folder of an already-downloaded LeRobot dataset, or None if not cached.

    Passing this as `root` lets LeRobot load the dataset without contacting the Hub, so runs
    survive network timeouts (and work with HF_HUB_OFFLINE=1).
    """
    from lerobot.utils.constants import HF_LEROBOT_HOME

    snaps = HF_LEROBOT_HOME / "hub" / f"datasets--{repo_id.replace('/', '--')}" / "snapshots"
    candidates = sorted(snaps.glob("*/meta/info.json"), key=lambda p: p.stat().st_mtime) if snaps.is_dir() else []
    return candidates[-1].parents[1].as_posix() if candidates else None


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logging.getLogger("lgrm")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment_info() -> dict:
    """Hardware and library versions, saved next to every experiment for reproducibility."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "packages": {p: _pkg_version(p) for p in ["lerobot", "transformers", "datasets", "numpy", "av"]},
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / 1024**3, 2)
        info["bf16_supported"] = torch.cuda.is_bf16_supported()
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            )
            info["nvidia_driver"] = out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return info
