"""Train and evaluate the action-conditioned world model on frozen DINOv2 features.

Task: given image features at frame t (both cameras), the robot state at t and the actions
t .. t+14, predict the image features at t+15 (0.5 s later). Episode-level v2 split; all
normalization statistics come from training episodes only.

Evaluation on the validation episodes, per camera, in raw DINOv2 feature units:
  * model:    MSE between predicted and true future features
  * copy:     MSE of "nothing changes" (future = current features)
  * shuffled: the model's MSE when every sample gets another sample's actions (fixed permutation)
  * the same three on high-motion samples (commanded motion above the 75th percentile of the
    TRAINING samples; the threshold is fixed before evaluation and saved with the results)

Usage:
    python scripts/train_world_model.py --config configs/wm_actions_s0.json
    python scripts/train_world_model.py --config configs/wm_actions_s0.json --overfit-check
    python scripts/train_world_model.py --config configs/wm_actions_s0.json --time-steps 200
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.winperf import disable_power_throttling  # noqa: E402

disable_power_throttling()  # see src/utils/winperf.py

from src.dataset.splits import load_split  # noqa: E402
from src.models.world_model import WorldModel, WorldModelConfig  # noqa: E402
from src.models.world_model_data import build_samples, future_actions, motion_score, shuffled_permutation  # noqa: E402
from src.utils.common import PROJECT_ROOT, read_json, set_seed, setup_logging, write_json  # noqa: E402

log = setup_logging()


class Data:
    """Features on the GPU (float16) plus normalized state/actions for train and val samples."""

    def __init__(self, cfg: dict, device: str):
        feat_path = PROJECT_ROOT / cfg["features"]
        meta = np.load(feat_path.parent / (feat_path.name + "_meta.npz"))
        feats = np.load(feat_path.with_suffix(".npy"), mmap_mode="r")
        split = load_split(PROJECT_ROOT / cfg["split_file"])
        h = cfg["horizon"]
        ep, fr = meta["episode_index"], meta["frame_index"]
        src, dst = build_samples(ep, fr, h)
        acts = future_actions(meta["all_episode_index"], meta["all_frame_index"], meta["all_action"], ep[src], fr[src], h)
        state = meta["state"][src]
        self.episode = ep[src]
        is_train = np.isin(self.episode, split["train"])
        is_val = np.isin(self.episode, split["val"])
        self.train, self.val = np.nonzero(is_train)[0], np.nonzero(is_val)[0]
        self.cameras = [str(c) for c in meta["cameras"]]

        # normalization statistics: TRAINING samples only
        tr_src, tr_dst = src[self.train], dst[self.train]
        f_src = np.asarray(feats[np.unique(tr_src)], dtype=np.float32)  # (n, cams, T, F)
        self.f_mean = f_src.mean(axis=(0, 2), keepdims=True)[0]  # (cams, 1, F)
        self.f_std = f_src.std(axis=(0, 2), keepdims=True)[0] + 1e-6
        delta = np.asarray(feats[tr_dst], dtype=np.float32) - np.asarray(feats[tr_src], dtype=np.float32)
        self.d_std = delta.std(axis=(0, 2), keepdims=True)[0] + 1e-6  # (cams, 1, F)
        del f_src, delta
        s_mean, s_std = state[self.train].mean(0), state[self.train].std(0) + 1e-6
        a_mean, a_std = acts[self.train].reshape(-1, acts.shape[2]).mean(0), acts[self.train].reshape(-1, acts.shape[2]).std(0) + 1e-6

        # high-motion threshold fixed from TRAINING samples, before any evaluation
        motion = motion_score(acts, state)
        self.motion = motion
        self.motion_threshold = float(np.quantile(motion[self.train], cfg.get("high_motion_quantile", 0.75)))

        dev = lambda x, dt=torch.float32: torch.as_tensor(np.array(x), dtype=dt, device=device)  # noqa: E731
        self.feats = dev(feats, torch.float16)  # whole feature table on the GPU (~0.65 GB)
        self.src, self.dst = dev(src, torch.long), dev(dst, torch.long)
        self.state = dev((state - s_mean) / s_std)
        self.actions = dev((acts - a_mean) / a_std)
        self.f_mean_t, self.f_std_t, self.d_std_t = dev(self.f_mean), dev(self.f_std), dev(self.d_std)
        self.norm_stats = {"state_mean": s_mean.tolist(), "state_std": s_std.tolist(),
                           "action_mean": a_mean.tolist(), "action_std": a_std.tolist()}

    def batch(self, idx: torch.Tensor, action_perm: torch.Tensor | None = None):
        """Normalized inputs, normalized target change, and raw current/future features for samples idx."""
        cur = self.feats[self.src[idx]].float()
        fut = self.feats[self.dst[idx]].float()
        x = (cur - self.f_mean_t) / self.f_std_t
        y = (fut - cur) / self.d_std_t
        a_idx = idx if action_perm is None else action_perm
        return x, self.state[idx], self.actions[a_idx], y, cur, fut


def lr_at(step: int, steps: int, warmup: int, lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def build(cfg: dict, device: str) -> WorldModel:
    keys = ("horizon", "d_model", "num_layers", "num_heads", "dropout", "use_actions")
    return WorldModel(WorldModelConfig(**{k: cfg[k] for k in keys})).to(device)


def train(model, data: Data, cfg: dict, steps: int, idx_pool: np.ndarray, device: str) -> list[dict]:
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    pool = torch.as_tensor(idx_pool)
    curve = []
    model.train()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, cfg["warmup_steps"], cfg["lr"])
        idx = pool[torch.randint(len(pool), (min(cfg["batch_size"], len(pool)),), generator=gen)].to(device)
        x, s, a, y, _, _ = data.batch(idx)
        loss = ((model(x, s, a) - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % cfg["log_freq"] == 0 or step == steps - 1:
            curve.append({"step": step, "loss": loss.item()})
            log.info("step %d/%d loss %.4f", step, steps, loss.item())
    return curve


@torch.no_grad()
def evaluate(model, data: Data, cfg: dict, device: str) -> dict:
    model.eval()
    val = torch.as_tensor(data.val, device=device)
    perm = torch.as_tensor(data.val[shuffled_permutation(len(data.val), cfg["eval_seed"])], device=device)
    sq = {k: [] for k in ("model", "copy", "shuffled")}
    for i in range(0, len(val), 256):
        idx = val[i : i + 256]
        x, s, a, _, cur, fut = data.batch(idx)
        pred = cur + model(x, s, a) * data.d_std_t
        sq["model"].append(((pred - fut) ** 2).mean(dim=(2, 3)))  # (B, cams)
        sq["copy"].append(((cur - fut) ** 2).mean(dim=(2, 3)))
        if cfg["use_actions"]:
            _, _, a_sh, _, _, _ = data.batch(idx, action_perm=perm[i : i + 256])
            sq["shuffled"].append(((cur + model(x, s, a_sh) * data.d_std_t - fut) ** 2).mean(dim=(2, 3)))
    per = {k: torch.cat(v).cpu().numpy() for k, v in sq.items() if v}  # (N_val, cams)
    high = data.motion[data.val] > data.motion_threshold
    episodes = data.episode[data.val]

    def summary(mask: np.ndarray) -> dict:
        out = {}
        for c, cam in enumerate(data.cameras):
            d = {f"mse_{k}": float(v[mask, c].mean()) for k, v in per.items()}
            d["skill_vs_copy"] = 1 - d["mse_model"] / d["mse_copy"]  # >0: better than copying
            if "mse_shuffled" in d:
                d["shuffle_increase"] = d["mse_shuffled"] / d["mse_model"] - 1  # >0: the model uses the actions
            out[cam.split(".")[-1]] = d
        return out

    return {
        "num_val_samples": int(len(data.val)),
        "num_high_motion_samples": int(high.sum()),
        "high_motion_threshold_deg": data.motion_threshold,
        "all": summary(np.ones(len(data.val), dtype=bool)),
        "high_motion": summary(high),
        "per_episode": {int(e): summary(episodes == e) for e in np.unique(episodes)},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--overfit-check", action="store_true", help="train on ONE batch; loss must drop > 90%%")
    p.add_argument("--time-steps", type=int, default=None, help="only time this many training steps")
    args = p.parse_args()
    cfg = read_json(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    out_dir = PROJECT_ROOT / "outputs" / "metrics" / cfg["name"]
    data = Data(cfg, device)
    log.info("%d train / %d val samples; high-motion threshold %.2f deg", len(data.train), len(data.val),
             data.motion_threshold)
    model = build(cfg, device)

    if args.overfit_check:
        rng = np.random.default_rng(cfg["seed"])
        one_batch = rng.choice(data.train, size=cfg["batch_size"], replace=False)
        # memorization test: no dropout, a fixed set of 64 samples, enough steps to fit them
        ocfg = {**cfg, "dropout": 0.0, "lr": 1e-3, "warmup_steps": 20, "log_freq": 100}
        model = build(ocfg, device)
        curve = train(model, data, ocfg, 1500, one_batch, device)
        ratio = curve[-1]["loss"] / curve[0]["loss"]
        write_json({"first_loss": curve[0]["loss"], "last_loss": curve[-1]["loss"], "ratio": ratio,
                    "passed": ratio < 0.1, "curve": curve}, out_dir / "overfit_check.json")
        log.info("overfit check: loss %.4f -> %.4f (ratio %.3f) %s", curve[0]["loss"], curve[-1]["loss"], ratio,
                 "PASSED" if ratio < 0.1 else "FAILED")
        sys.exit(0 if ratio < 0.1 else 1)

    if args.time_steps:
        torch.cuda.synchronize() if device == "cuda" else None
        t0 = time.time()
        train(model, data, {**cfg, "log_freq": 10**9}, args.time_steps, data.train, device)
        torch.cuda.synchronize() if device == "cuda" else None
        sps = (time.time() - t0) / args.time_steps
        log.info("%.4f s/step -> %d steps in 12 min", sps, int(720 / sps))
        write_json({"steps": args.time_steps, "s_per_step": sps}, out_dir / "timing.json")
        return

    if (out_dir / "metrics.json").exists():
        log.info("%s already evaluated; skipping.", cfg["name"])
        return
    t0 = time.time()
    curve = train(model, data, cfg, cfg["steps"], data.train, device)
    train_s = time.time() - t0
    res = evaluate(model, data, cfg, device)
    res.update(name=cfg["name"], config=cfg, train_seconds=round(train_s, 1), loss_curve=curve,
               num_train_samples=int(len(data.train)), num_parameters=sum(p.numel() for p in model.parameters()),
               normalization="per-camera per-dim feature mean/std and change std from training episodes only",
               peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None)
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints" / cfg["name"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg, "norm": data.norm_stats}, ckpt_dir / "model.pt")
    write_json(res, out_dir / "metrics.json")
    for cam, d in res["all"].items():
        log.info("%s: model %.4f copy %.4f skill %.3f %s", cam, d["mse_model"], d["mse_copy"], d["skill_vs_copy"],
                 f"shuffled {d['mse_shuffled']:.4f}" if "mse_shuffled" in d else "")


if __name__ == "__main__":
    main()
