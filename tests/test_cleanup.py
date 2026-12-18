import json

import numpy as np
import pytest

from src.utils.cleanup import check_evaluation, remove_training_state


def make_run(tmp_path, *, pred=None, metric_ckpt=None, status="valid"):
    ckpt = tmp_path / "outputs/checkpoints/run/attempt_1/checkpoints/000020/pretrained_model"
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(b"weights")
    state = ckpt.parent / "training_state"
    state.mkdir()
    (state / "optimizer_state.safetensors").write_bytes(b"opt")
    rel = ckpt.relative_to(tmp_path).as_posix()
    mdir = tmp_path / "outputs/metrics/run"
    mdir.mkdir(parents=True)
    (mdir / "run_status.json").write_text(json.dumps({"status": status, "checkpoint": rel}))
    (mdir / "eval_metrics.json").write_text(json.dumps(
        {"checkpoint": metric_ckpt or rel, "val_loss": 0.2, "mse": 40.0, "mae": 4.0, "first_step_mae": 1.5}))
    pred = np.zeros((3, 50, 6)) if pred is None else pred
    np.savez(mdir / "eval_predictions.npz", pred=pred, target=np.zeros_like(pred))
    return mdir, ckpt, state


def test_deletes_only_training_state(tmp_path):
    mdir, ckpt, state = make_run(tmp_path)
    remove_training_state(mdir / "run_status.json", mdir, tmp_path)
    assert not state.exists()
    assert (ckpt / "model.safetensors").exists()
    assert json.loads((mdir / "run_status.json").read_text())["training_state_deleted"] is True


def test_refuses_when_predictions_not_finite(tmp_path):
    bad = np.zeros((3, 50, 6))
    bad[0, 0, 0] = np.nan
    mdir, _, state = make_run(tmp_path, pred=bad)
    with pytest.raises(RuntimeError):
        remove_training_state(mdir / "run_status.json", mdir, tmp_path)
    assert state.exists()


def test_refuses_when_metrics_belong_to_another_checkpoint(tmp_path):
    mdir, _, state = make_run(tmp_path, metric_ckpt="somewhere/else")
    assert check_evaluation(mdir, "outputs/checkpoints/run/attempt_1/checkpoints/000020/pretrained_model")
    with pytest.raises(RuntimeError):
        remove_training_state(mdir / "run_status.json", mdir, tmp_path)
    assert state.exists()


def test_refuses_invalid_run(tmp_path):
    mdir, _, state = make_run(tmp_path, status="invalid")
    with pytest.raises(RuntimeError):
        remove_training_state(mdir / "run_status.json", mdir, tmp_path)
    assert state.exists()
