"""End-to-end check of scripts/train_world_model.py on tiny dummy feature files (CPU)."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_world_model as twm  # noqa: E402


def make_dummy(tmp_path, n_eps=6, length=60, stride=3):
    rng = np.random.default_rng(0)
    all_ep = np.repeat(np.arange(n_eps), length)
    all_fr = np.tile(np.arange(length), n_eps)
    all_act = rng.normal(size=(n_eps * length, 6)).astype(np.float32)
    keep = all_fr % stride == 0
    n = int(keep.sum())
    feats = rng.normal(size=(n, 2, 64, 384)).astype(np.float16)
    base = tmp_path / "feat"
    np.save(base.with_suffix(".npy"), feats)
    np.savez(tmp_path / "feat_meta.npz", episode_index=all_ep[keep], frame_index=all_fr[keep],
             state=all_act[keep], all_episode_index=all_ep, all_frame_index=all_fr, all_action=all_act,
             all_state=all_act, cameras=np.array(["observation.images.top", "observation.images.wrist"]))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [0, 1, 2, 3], "val": [4, 5]}))
    return {"name": "wm_test", "features": str(base), "split_file": str(split), "horizon": 15, "use_actions": True,
            "seed": 0, "eval_seed": 0, "steps": 5, "batch_size": 8, "lr": 1e-3, "weight_decay": 0.01,
            "warmup_steps": 2, "log_freq": 1, "d_model": 32, "num_layers": 1, "num_heads": 2, "dropout": 0.0,
            "high_motion_quantile": 0.75}


def test_data_has_no_episode_leakage_and_no_targets_past_the_end(tmp_path):
    cfg = make_dummy(tmp_path)
    data = twm.Data(cfg, "cpu")
    assert set(data.episode[data.train]) == {0, 1, 2, 3} and set(data.episode[data.val]) == {4, 5}
    # frames 0..44 have a target at +15 within a 60-frame episode (stride 3): 15 samples per episode
    assert len(data.train) == 4 * 15 and len(data.val) == 2 * 15


def test_train_and_evaluate_end_to_end(tmp_path):
    cfg = make_dummy(tmp_path)
    torch.manual_seed(0)
    data = twm.Data(cfg, "cpu")
    model = twm.build(cfg, "cpu")
    # untrained model (zero head) is exactly the copy baseline
    res0 = twm.evaluate(model, data, cfg, "cpu")
    for cam in ("top", "wrist"):
        assert abs(res0["all"][cam]["mse_model"] - res0["all"][cam]["mse_copy"]) < 1e-5
        assert abs(res0["all"][cam]["skill_vs_copy"]) < 1e-5
    curve = twm.train(model, data, cfg, cfg["steps"], data.train, "cpu")
    assert len(curve) == cfg["steps"]
    res = twm.evaluate(model, data, cfg, "cpu")
    assert res["num_val_samples"] == 30
    assert 0 <= res["num_high_motion_samples"] <= 30
    assert set(res["all"]) == {"top", "wrist"} and "mse_shuffled" in res["all"]["top"]
    assert set(res["per_episode"]) == {4, 5}


def test_model_without_actions_has_no_shuffle_metric(tmp_path):
    cfg = {**make_dummy(tmp_path), "use_actions": False}
    data = twm.Data(cfg, "cpu")
    res = twm.evaluate(twm.build(cfg, "cpu"), data, cfg, "cpu")
    assert "mse_shuffled" not in res["all"]["top"]
