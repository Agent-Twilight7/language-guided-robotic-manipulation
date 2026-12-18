"""Free disk space after a run is evaluated: delete only its optimizer / training state.

A LeRobot checkpoint is `<step>/pretrained_model/` (the weights, kept) plus `<step>/training_state/`
(optimizer, scheduler, RNG: only needed to resume training, which clean runs never do).
Nothing is deleted unless the run's evaluation files exist and pass basic sanity checks.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np

from src.utils.common import read_json, write_json


def is_link(path: Path) -> bool:
    """True for symlinks and Windows junctions: never delete *through* one of these."""
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def check_evaluation(metrics_dir: Path, checkpoint: str, chunk: int = 50, action_dim: int = 6) -> list[str]:
    """Problems with a run's evaluation outputs (empty list = OK)."""
    problems = []
    mpath, ppath = metrics_dir / "eval_metrics.json", metrics_dir / "eval_predictions.npz"
    if not mpath.exists() or not ppath.exists():
        return [f"missing {mpath.name} or {ppath.name}"]
    m = read_json(mpath)
    if Path(m.get("checkpoint", "")).as_posix().rstrip("/") != Path(checkpoint).as_posix().rstrip("/"):
        problems.append(f"metrics are for {m.get('checkpoint')}, not {checkpoint}")
    for k in ("val_loss", "mse", "mae", "first_step_mae"):
        if not isinstance(m.get(k), (int, float)) or not math.isfinite(m[k]):
            problems.append(f"metric {k} missing or not finite")
    arr = np.load(ppath)
    pred = arr["pred"]
    if pred.ndim != 3 or pred.shape[1:] != (chunk, action_dim) or pred.shape != arr["target"].shape:
        problems.append(f"unexpected prediction shape {pred.shape}")
    if not np.isfinite(pred).all():
        problems.append("predictions contain NaN/inf")
    return problems


def remove_training_state(status_path: Path, metrics_dir: Path, project_root: Path) -> Path:
    """Delete `<checkpoint>/../training_state` of a valid, evaluated run. Returns the deleted path."""
    status = read_json(status_path)
    if status.get("status") != "valid" or not status.get("checkpoint"):
        raise RuntimeError(f"{status_path}: run is not valid; refusing to delete anything")
    problems = check_evaluation(metrics_dir, status["checkpoint"])
    if problems:
        raise RuntimeError(f"evaluation not verified, nothing deleted: {problems}")
    ckpt = project_root / status["checkpoint"]
    state = ckpt.parent / "training_state"
    # Walk from the project root down to training_state: no component may be a link.
    rel = state.relative_to(project_root)
    cur = project_root
    for part in rel.parts:
        cur = cur / part
        if is_link(cur):
            raise RuntimeError(f"{cur} is a link/junction; refusing to delete through it")
    if not (ckpt / "model.safetensors").exists():
        raise RuntimeError(f"model weights missing at {ckpt}; refusing to delete training state")
    if state.exists():
        shutil.rmtree(state)
    write_json({**status, "training_state_deleted": True}, status_path)
    return state
