"""Extract frozen DINOv2-small image features for the world-model experiment.

For both cameras and every 3rd frame of every episode:
  frame (480x640) -> resize to 224x224 (whole frame, no crop) -> DINOv2-small -> 16x16 patch tokens
  (384-d) -> 2x2 average pooling -> 8x8 = 64 tokens -> float16.

Each camera is one MP4 with all episodes back to back, so it is decoded once, front to back
(PyAV), and frames are mapped to (episode, frame_index) with the episode timestamps from the
dataset metadata.

Outputs (git-ignored):
    data/features/dinov2_small_stride3.npy        (N, 2, 64, 384) float16, cameras [top, wrist]
    data/features/dinov2_small_stride3_meta.npz   episode_index, frame_index, state for the N rows,
                                                  plus action/state/episode/frame for ALL frames

Usage:
    python scripts/extract_features.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.winperf import disable_power_throttling  # noqa: E402

disable_power_throttling()  # see src/utils/winperf.py

from src.utils.common import PROJECT_ROOT, dataset_root, read_json, setup_logging, write_json  # noqa: E402

log = setup_logging()
CAMERAS = ["observation.images.top", "observation.images.wrist"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def pool_tokens(hidden: torch.Tensor, grid: int = 16, out_grid: int = 8) -> torch.Tensor:
    """(B, 1 + grid*grid, C) DINOv2 output -> (B, out_grid*out_grid, C): drop CLS, average-pool patches."""
    b, n, c = hidden.shape
    if n != 1 + grid * grid:
        raise ValueError(f"expected {1 + grid * grid} tokens, got {n}")
    patches = hidden[:, 1:].reshape(b, grid, grid, c).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(patches, out_grid)
    return pooled.flatten(2).transpose(1, 2)


def video_frame_map(episodes: pd.DataFrame, cam: str, fps: int, stride: int) -> dict[int, tuple[int, int]]:
    """Global video frame number -> (episode, frame_index) for every `stride`-th frame of each episode."""
    out = {}
    for _, row in episodes.iterrows():
        start = int(round(row[f"videos/{cam}/from_timestamp"] * fps))
        for j in range(0, int(row["length"]), stride):
            out[start + j] = (int(row["episode_index"]), j)
    return out


@torch.no_grad()
def encode(model, frames: list[np.ndarray], device: str) -> np.ndarray:
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0  # (B, 3, H, W)
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    x = ((x - MEAN) / STD).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
        hidden = model(pixel_values=x).last_hidden_state
    return pool_tokens(hidden.float()).half().cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="lerobot/svla_so100_pickplace")
    p.add_argument("--model", default="facebook/dinov2-small")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", default="data/features/dinov2_small_stride3")
    p.add_argument("--max-frames", type=int, default=None, help="debug: stop after this many frames per camera")
    args = p.parse_args()

    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(dataset_root(args.dataset))
    info = read_json(root / "meta" / "info.json")
    fps = int(info["fps"])
    episodes = pd.concat(pd.read_parquet(f) for f in sorted((root / "meta" / "episodes").rglob("*.parquet")))
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    frames_df = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet")))
    frames_df = frames_df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)

    # Rows we keep: every `stride`-th frame of each episode, same order for both cameras.
    keep = frames_df[frames_df["frame_index"] % args.stride == 0]
    keys = list(zip(keep["episode_index"].astype(int), keep["frame_index"].astype(int)))
    row_of = {k: i for i, k in enumerate(keys)}
    feats = np.zeros((len(keys), len(CAMERAS), 64, 384), dtype=np.float16)
    filled = np.zeros((len(keys), len(CAMERAS)), dtype=bool)

    model = AutoModel.from_pretrained(args.model).to(device).eval()
    for c, cam in enumerate(CAMERAS):
        if episodes[f"videos/{cam}/file_index"].nunique() != 1 or episodes[f"videos/{cam}/chunk_index"].nunique() != 1:
            raise NotImplementedError("this script expects one video file per camera")
        fmap = video_frame_map(episodes, cam, fps, args.stride)
        path = root / "videos" / cam / "chunk-000" / "file-000.mp4"
        t0, buf, rows, n = time.time(), [], [], 0
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                gidx = int(round(float(frame.pts * stream.time_base) * fps))
                if gidx in fmap:
                    buf.append(frame.to_ndarray(format="rgb24"))
                    rows.append(row_of[fmap[gidx]])
                if len(buf) == args.batch_size:
                    feats[rows, c] = encode(model, buf, device)
                    filled[rows, c] = True
                    n += len(buf)
                    buf, rows = [], []
                    if args.max_frames and n >= args.max_frames:
                        break
            if buf:
                feats[rows, c] = encode(model, buf, device)
                filled[rows, c] = True
                n += len(buf)
        log.info("%s: %d frames in %.0f s", cam, n, time.time() - t0)

    if not args.max_frames and not filled.all():
        missing = [keys[i] for i in np.nonzero(~filled.all(axis=1))[0][:10]]
        raise RuntimeError(f"{(~filled).sum()} (row, camera) features missing, e.g. {missing}")
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".npy"), feats)
    np.savez_compressed(
        out.parent / (out.name + "_meta.npz"),
        episode_index=keep["episode_index"].to_numpy(np.int64), frame_index=keep["frame_index"].to_numpy(np.int64),
        state=np.stack(keep["observation.state"].to_numpy()).astype(np.float32),
        all_episode_index=frames_df["episode_index"].to_numpy(np.int64),
        all_frame_index=frames_df["frame_index"].to_numpy(np.int64),
        all_action=np.stack(frames_df["action"].to_numpy()).astype(np.float32),
        all_state=np.stack(frames_df["observation.state"].to_numpy()).astype(np.float32),
        cameras=np.array(CAMERAS),
    )
    write_json({"model": args.model, "stride": args.stride, "rows": len(keys), "shape": list(feats.shape),
                "dtype": "float16", "resize": "whole frame to 224x224, bicubic", "pooling": "16x16 -> 8x8 avg",
                "size_gb": round(feats.nbytes / 1e9, 3)}, out.parent / (out.name + "_info.json"))
    log.info("saved %s %s (%.2f GB)", out.with_suffix(".npy"), feats.shape, feats.nbytes / 1e9)


if __name__ == "__main__":
    main()
