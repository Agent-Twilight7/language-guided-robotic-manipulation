"""Offline evaluation of a SmolVLA checkpoint on held-out demonstration episodes.

The policy and its pre/post-processors are built exactly the way `lerobot-train` builds them
(same `make_policy` / `make_pre_post_processors` calls, same rename map, same dataset
normalization statistics), so the pretrained baseline and every fine-tuned checkpoint see
identical inputs and are scored in the same units.

Two kinds of numbers come out:
  * Action-prediction error: sample a full 50-step action chunk with the flow-matching
    sampler (fixed noise) and compare it to the recorded demonstration, in raw joint units.
  * Validation flow-matching loss: the training objective on held-out data, with a fixed
    noise/timestep draw so it is comparable between checkpoints.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from lerobot.configs import PreTrainedConfig
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.processor import rename_stats

from src.evaluation.metrics import action_metrics, per_step_mae
from src.utils.common import RENAME_MAP, dataset_root, resolve_model_path

log = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    checkpoint: str  # Hub id or local `pretrained_model` directory
    dataset: str
    episodes: list[int]
    frame_stride: int = 10  # evaluate every Nth frame of each episode
    batch_size: int = 8
    seed: int = 0
    device: str = "cuda"
    max_samples: int | None = None
    compute_actions: bool = True  # False = only the (cheap) validation loss


def load_policy(checkpoint: str, ds_meta, device: str):
    """Build policy + processors the same way lerobot_train.py does (minus training state)."""
    path = resolve_model_path(checkpoint)
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = Path(path)
    cfg.device = device
    policy = make_policy(cfg=cfg, ds_meta=ds_meta, rename_map=RENAME_MAP)
    stats = rename_stats(ds_meta.stats, RENAME_MAP)
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=path,
        dataset_stats=stats,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "normalizer_processor": {
                "stats": stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
            "rename_observations_processor": {"rename_map": RENAME_MAP},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "stats": stats,
                "features": policy.config.output_features,
                "norm_map": policy.config.normalization_mapping,
            },
        },
    )
    policy.eval()
    return policy, pre, post


def frame_indices(dataset: LeRobotDataset, stride: int) -> list[int]:
    """Dataset-local indices of every `stride`-th frame within each loaded episode."""
    ep_col = np.asarray(dataset.hf_dataset["episode_index"]).reshape(-1)
    fr_col = np.asarray(dataset.hf_dataset["frame_index"]).reshape(-1)
    idx = np.nonzero(fr_col % stride == 0)[0]
    log.info("Selected %d frames from %d episodes (stride %d)", len(idx), len(np.unique(ep_col)), stride)
    return idx.tolist()


@torch.no_grad()
def evaluate(cfg: EvalConfig) -> dict:
    torch.manual_seed(cfg.seed)
    # Load the held-out episodes; action chunks (50 future steps) come from the policy config.
    probe = PreTrainedConfig.from_pretrained(resolve_model_path(cfg.checkpoint))
    root = dataset_root(cfg.dataset)
    meta_ds = LeRobotDataset(cfg.dataset, root=root, episodes=cfg.episodes[:1])
    delta = resolve_delta_timestamps(probe, meta_ds.meta, RENAME_MAP)
    dataset = LeRobotDataset(cfg.dataset, root=root, episodes=cfg.episodes, delta_timestamps=delta)

    policy, pre, post = load_policy(cfg.checkpoint, dataset.meta, cfg.device)
    chunk, max_action_dim = policy.config.chunk_size, policy.config.max_action_dim
    action_dim = policy.config.output_features["action"].shape[0]

    indices = frame_indices(dataset, cfg.frame_stride)
    if cfg.max_samples:
        indices = indices[: cfg.max_samples]
    loader = DataLoader(Subset(dataset, indices), batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    # Separate, fixed random streams: the loss draws are identical whether or not actions are sampled,
    # and every checkpoint sees exactly the same noise.
    loss_gen = torch.Generator().manual_seed(cfg.seed)
    act_gen = torch.Generator().manual_seed(cfg.seed + 1)
    preds, targets, valids, states, eps, frames, losses = [], [], [], [], [], [], []
    for i, batch in enumerate(loader):
        gt_action = batch["action"].numpy()  # raw units, (B, chunk, D)
        is_pad = batch["action_is_pad"].numpy()
        eps.append(batch["episode_index"].numpy().reshape(-1))
        frames.append(batch["frame_index"].numpy().reshape(-1))
        states.append(batch["observation.state"].numpy())

        proc = pre(batch)
        bsz = gt_action.shape[0]

        # 1) validation flow-matching loss with a fixed (noise, time) draw
        noise = torch.randn(bsz, chunk, max_action_dim, generator=loss_gen).to(cfg.device)
        u = torch.rand(bsz, generator=loss_gen)  # tau ~ Beta(1.5, 1) via inverse CDF: F(x) = x^1.5
        time = (u ** (1 / 1.5) * 0.999 + 0.001).to(cfg.device)
        loss, _ = policy.forward(proc, noise=noise, time=time)
        losses.append(float(loss) * bsz)

        # 2) sample an action chunk and un-normalize it back to raw joint units
        if cfg.compute_actions:
            noise = torch.randn(bsz, chunk, max_action_dim, generator=act_gen).to(cfg.device)
            policy.reset()
            pred = policy.predict_action_chunk(proc, noise=noise)
            pred = post(pred).float().numpy()
            if pred.shape != gt_action.shape:
                raise RuntimeError(f"prediction {pred.shape} vs ground truth {gt_action.shape}")
            preds.append(pred)
            targets.append(gt_action)
            valids.append(~is_pad)
        if i % 10 == 0:
            log.info("batch %d/%d", i + 1, len(loader))

    n = sum(len(e) for e in eps)
    result: dict = {
        "checkpoint": cfg.checkpoint,
        "num_episodes": len(cfg.episodes),
        "val_loss": sum(losses) / n,
        "chunk_size": chunk,
        "action_dim": action_dim,
        "action_names": dataset.meta.features["action"]["names"],
    }
    arrays: dict[str, np.ndarray] = {
        "episode_index": np.concatenate(eps),
        "frame_index": np.concatenate(frames),
        "state": np.concatenate(states),
    }
    if cfg.compute_actions:
        P, T, V = np.concatenate(preds), np.concatenate(targets), np.concatenate(valids)
        std = np.asarray(dataset.meta.stats["action"]["std"], dtype=np.float64).reshape(-1)
        result.update(action_metrics(P, T, V, scale=std))
        result["per_step_mae"] = per_step_mae(P, T, V).tolist()
        arrays.update(pred=P, target=T, valid=V)
    return {"metrics": result, "arrays": arrays}
