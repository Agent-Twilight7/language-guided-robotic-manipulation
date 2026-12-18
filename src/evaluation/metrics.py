"""Action-prediction metrics (pure NumPy, so they are easy to unit-test).

Shapes used throughout:
    pred, target: (N, T, D)  N samples, T action-chunk steps, D action dimensions
    valid:        (N, T)     True where the target step lies inside the episode
                             (chunks near the end of an episode are padded by LeRobot)
"""

from __future__ import annotations

import numpy as np


def _check(pred: np.ndarray, target: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} != target shape {target.shape}")
    if pred.ndim != 3:
        raise ValueError(f"expected (N, T, D) arrays, got {pred.shape}")
    if valid is None:
        valid = np.ones(pred.shape[:2], dtype=bool)
    if valid.shape != pred.shape[:2]:
        raise ValueError(f"valid mask shape {valid.shape} != {pred.shape[:2]}")
    if not valid.any():
        raise ValueError("valid mask has no True entries")
    return valid.astype(bool)


def per_dim_errors(pred: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """MSE and MAE for each action dimension, averaged over valid (sample, step) pairs."""
    valid = _check(pred, target, valid)
    err = (pred - target)[valid]  # (num_valid, D)
    return {"mse": (err**2).mean(axis=0), "mae": np.abs(err).mean(axis=0)}


def per_step_mae(pred: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """MAE (averaged over dims) as a function of how far ahead in the chunk the step is: shape (T,)."""
    valid = _check(pred, target, valid)
    abs_err = np.abs(pred - target).mean(axis=2)  # (N, T)
    counts = valid.sum(axis=0)
    sums = (abs_err * valid).sum(axis=0)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def action_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> dict[str, float | list[float]]:
    """Summary metrics for predicted vs. ground-truth action chunks.

    `scale` (shape (D,), e.g. the dataset's per-dimension action std) gives *normalized* errors,
    so dimensions with large ranges do not dominate the average.
    """
    valid = _check(pred, target, valid)
    dims = per_dim_errors(pred, target, valid)
    out: dict[str, float | list[float]] = {
        "mse": float(dims["mse"].mean()),
        "mae": float(dims["mae"].mean()),
        "per_dim_mse": dims["mse"].tolist(),
        "per_dim_mae": dims["mae"].tolist(),
        # The first predicted step is the action a robot would execute next.
        "first_step_mae": float(np.abs(pred[:, 0] - target[:, 0])[valid[:, 0]].mean()),
        "num_samples": int(pred.shape[0]),
        "num_valid_steps": int(valid.sum()),
    }
    if scale is not None:
        scale = np.asarray(scale, dtype=np.float64)
        if scale.shape != (pred.shape[2],):
            raise ValueError(f"scale shape {scale.shape} != ({pred.shape[2]},)")
        nd = per_dim_errors(pred / scale, target / scale, valid)
        out["normalized_mse"] = float(nd["mse"].mean())
        out["normalized_mae"] = float(nd["mae"].mean())
    return out
