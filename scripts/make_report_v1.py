"""v1 report: rebuild the v1 plots and tables from the archived v1 metrics (outputs/legacy_v1/).

The current (v2) report is scripts/make_report.py.

Reads outputs/metrics/<run>/{eval_metrics.json, eval_predictions.npz, val_curve.json, train.log}
and writes outputs/plots/*.png, outputs/metrics/results_table.md, outputs/metrics/results_summary.json.
Runs that do not exist yet are skipped.

Usage:
    python scripts/make_report_v1.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import action_metrics  # noqa: E402
from src.utils.common import PROJECT_ROOT, read_json, setup_logging, write_json  # noqa: E402

log = setup_logging()
M = PROJECT_ROOT / "outputs" / "legacy_v1" / "metrics"
P = PROJECT_ROOT / "outputs" / "legacy_v1" / "plots"
BASE = "baseline_pretrained"
MAIN = "finetune_data100"
LABELS = {
    BASE: "Pretrained (zero-shot)",
    "finetune_data25": "Fine-tuned, 25% data",
    "finetune_data50": "Fine-tuned, 50% data",
    MAIN: "Fine-tuned, 100% data",
    "finetune_holdout_pos1": "Fine-tuned, position 1 held out",
}
C_BASE, C_FT = "#9aa0a6", "#1a73e8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})


def load(run: str, suffix: str = "") -> tuple[dict, dict] | None:
    mp, ap = M / run / f"eval_metrics{suffix}.json", M / run / f"eval_predictions{suffix}.npz"
    if not mp.exists() or not ap.exists():
        return None
    return read_json(mp), dict(np.load(ap))


def parse_train_log(path: Path, total_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """(step, train loss) pairs from a lerobot-train log.

    LeRobot prints `step:1K` for every step in 1000-1999, so the exact step is taken from the
    tqdm counter (`1450/5000 [...]`) printed right before each log line. If a run was resumed,
    the later attempt overwrites overlapping steps. A resumed run's tqdm counts only the remaining
    steps (e.g. `50/4000` when resuming at step 1000 of 5000), hence the offset.
    """
    pat = re.compile(r"(\d+)/(\d+) \[[^\]]*\]INFO.*? loss:([0-9.]+)")
    by_step: dict[int, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        for m in pat.finditer(line):
            offset = total_steps - int(m.group(2))
            by_step[offset + int(m.group(1))] = float(m.group(3))
    steps = np.array(sorted(by_step))
    return steps, np.array([by_step[s] for s in steps])


def subset_metrics(arr: dict, episodes: list[int], std: np.ndarray) -> dict:
    sel = np.isin(arr["episode_index"], episodes)
    return action_metrics(arr["pred"][sel], arr["target"][sel], arr["valid"][sel], scale=std)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(P / name, dpi=120)
    plt.close(fig)
    log.info("wrote %s", name)


def main() -> None:
    P.mkdir(parents=True, exist_ok=True)
    runs = {r: load(r) for r in LABELS}
    runs = {r: v for r, v in runs.items() if v is not None}
    if BASE not in runs:
        sys.exit("No baseline evaluation found; run scripts/evaluate.py first.")
    std = np.asarray(read_json(PROJECT_ROOT / "outputs" / "metrics" / "dataset_report.json")["stats"]["action"]["std"])
    names = runs[BASE][0]["action_names"]
    summary: dict = {"runs": {}}

    # ---------------- 1. results table
    rows = ["| Model | Train episodes | Val flow-matching loss | Action MSE | Action MAE (deg) | "
            "First-step MAE (deg) | Normalized MAE |", "|---|---|---|---|---|---|---|"]
    for r, (m, _) in runs.items():
        n_train = "0 (zero-shot)" if r == BASE else len(read_json(M / r / "experiment.json")["train_episodes"])
        rows.append(f"| {LABELS[r]} | {n_train} | {m['val_loss']:.4f} | {m['mse']:.2f} | {m['mae']:.2f} | "
                    f"{m['first_step_mae']:.2f} | {m['normalized_mae']:.3f} |")
        summary["runs"][r] = {k: m[k] for k in ("val_loss", "mse", "mae", "first_step_mae", "normalized_mse",
                                                 "normalized_mae", "per_dim_mae", "num_samples")}
        summary["runs"][r]["train_episodes"] = n_train
    table = "\n".join(rows)

    # per-dimension table (baseline vs main)
    if MAIN in runs:
        b, f = runs[BASE][0]["per_dim_mae"], runs[MAIN][0]["per_dim_mae"]
        dim_rows = ["| Joint | Pretrained MAE | Fine-tuned MAE | Reduction |", "|---|---|---|---|"]
        for n, x, y in zip(names, b, f):
            dim_rows.append(f"| {n} | {x:.2f} | {y:.2f} | {100 * (1 - y / x):.0f}% |")
        table += "\n\nPer-joint MAE (degrees; gripper in its own units), held-out episodes:\n\n" + "\n".join(dim_rows)

    # ---------------- 2. MSE / MAE bars
    order = [r for r in [BASE, "finetune_data25", "finetune_data50", MAIN] if r in runs]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, title in zip(axes, ["mse", "mae", "val_loss"],
                              ["Action MSE (deg²)", "Action MAE (deg)", "Val flow-matching loss"]):
        vals = [runs[r][0][key] for r in order]
        bars = ax.bar(range(len(order)), vals, color=[C_BASE] + [C_FT] * (len(order) - 1))
        ax.bar_label(bars, fmt="%.3g", fontsize=8)
        ax.set_xticks(range(len(order)), [LABELS[r].replace(", ", "\n") for r in order], fontsize=8)
        ax.set_title(title)
    fig.suptitle("Held-out episodes: pretrained vs. fine-tuned SmolVLA")
    save(fig, "compare_mse_mae.png")

    # ---------------- 3. per-dimension error
    if MAIN in runs:
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(9, 3.8))
        ax.bar(x - 0.2, runs[BASE][0]["per_dim_mae"], 0.4, label=LABELS[BASE], color=C_BASE)
        ax.bar(x + 0.2, runs[MAIN][0]["per_dim_mae"], 0.4, label=LABELS[MAIN], color=C_FT)
        ax.set_xticks(x, [n.replace("main_", "") for n in names])
        ax.set_ylabel("MAE over 50-step chunk")
        ax.set_title("Per-joint action error on held-out episodes")
        ax.legend()
        save(fig, "per_dim_error.png")

        # error vs. prediction horizon
        fig, ax = plt.subplots(figsize=(7, 3.8))
        t = np.arange(len(runs[BASE][0]["per_step_mae"])) / 30.0
        ax.plot(t, runs[BASE][0]["per_step_mae"], color=C_BASE, label=LABELS[BASE])
        ax.plot(t, runs[MAIN][0]["per_step_mae"], color=C_FT, label=LABELS[MAIN])
        ax.set_xlabel("seconds ahead within the predicted chunk")
        ax.set_ylabel("MAE (deg)")
        ax.set_title("Error grows with prediction horizon")
        ax.legend()
        save(fig, "error_vs_horizon.png")

    # ---------------- 4. trajectories: stitch the first `stride` steps of each chunk
    if MAIN in runs:
        arr_b, arr_f = runs[BASE][1], runs[MAIN][1]
        stride = int(runs[MAIN][0].get("frame_stride", 10))
        ep = int(np.unique(arr_f["episode_index"])[0])
        fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True)
        for arr, color, label in [(arr_b, C_BASE, LABELS[BASE]), (arr_f, C_FT, LABELS[MAIN])]:
            sel = np.nonzero(arr["episode_index"] == ep)[0]
            order_ = sel[np.argsort(arr["frame_index"][sel])]
            pred = np.concatenate([arr["pred"][i, :stride] for i in order_])
            gt = np.concatenate([arr["target"][i, :stride] for i in order_])
            valid = np.concatenate([arr["valid"][i, :stride] for i in order_])
            t = np.arange(len(pred)) / 30.0
            for d, ax in enumerate(axes.flat):
                if label == LABELS[BASE]:
                    ax.plot(t[valid], gt[valid, d], color="black", lw=1.6, label="ground truth")
                ax.plot(t[valid], pred[valid, d], color=color, lw=1.1, label=label)
                ax.set_title(names[d].replace("main_", ""))
        for ax in axes[1]:
            ax.set_xlabel("time [s]")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Held-out episode {ep}: predicted vs. ground-truth actions "
                     f"(new chunk every {stride} frames, first {stride} steps shown)")
        save(fig, "trajectory_comparison.png")

    # ---------------- 5. training vs. validation loss
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for r, color in [(MAIN, C_FT), ("finetune_data50", "#34a853"), ("finetune_data25", "#fbbc04")]:
        logp = M / r / "train.log"
        if not logp.exists():
            continue
        s, l = parse_train_log(logp, read_json(M / r / "experiment.json")["config"]["steps"])
        if len(s) and r == MAIN:
            ax.plot(s, l, color=color, alpha=0.45, lw=1, label=f"train loss ({LABELS[r]})")
        vc = M / r / "val_curve.json"
        if vc.exists():
            curve = read_json(vc)
            xs = [0] + [c["step"] for c in curve]
            ys = [runs[BASE][0]["val_loss"]] + [c["val_loss"] for c in curve]
            ax.plot(xs, ys, "o-", color=color, label=f"val loss ({LABELS[r]})")
    ax.set_xlabel("training step")
    ax.set_ylabel("flow-matching loss")
    ax.set_title("Training vs. validation loss (validation = 10 held-out episodes)")
    ax.legend(fontsize=8)
    save(fig, "train_val_loss.png")

    # ---------------- 6. Experiment A: data quantity
    qa = [(r, len(read_json(M / r / "experiment.json")["train_episodes"]))
          for r in ["finetune_data25", "finetune_data50", MAIN] if r in runs]
    if len(qa) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, key, title in zip(axes, ["mae", "val_loss"], ["Action MAE (deg)", "Val flow-matching loss"]):
            ax.plot([n for _, n in qa], [runs[r][0][key] for r, _ in qa], "o-", color=C_FT, label="fine-tuned")
            ax.axhline(runs[BASE][0][key], color=C_BASE, ls="--", label="pretrained (zero-shot)")
            ax.set_xlabel("# training demonstrations")
            ax.set_title(title)
            ax.legend(fontsize=8)
        fig.suptitle("Experiment A: effect of the number of demonstrations (same steps, same eval set)")
        save(fig, "exp_a_data_quantity.png")
        summary["experiment_a"] = {r: {"train_episodes": n, "mae": runs[r][0]["mae"],
                                       "val_loss": runs[r][0]["val_loss"]} for r, n in qa}

    # ---------------- 7. Experiment B: held-out cube position
    pg = PROJECT_ROOT / "configs" / "position_groups.json"
    if pg.exists() and "finetune_holdout_pos1" in runs and MAIN in runs:
        groups = read_json(pg)["groups"]
        val_eps = read_json(PROJECT_ROOT / "configs" / "split_v1.json")["val"]
        g1 = [e for e in val_eps if e in groups["1"]]
        rest = [e for e in val_eps if e not in groups["1"]]
        res = {}
        for r in [BASE, MAIN, "finetune_holdout_pos1"]:
            arr = runs[r][1]
            res[r] = {"position_1_val": subset_metrics(arr, g1, std)["mae"],
                      "other_positions_val": subset_metrics(arr, rest, std)["mae"]}
        fig, ax = plt.subplots(figsize=(8, 3.8))
        x = np.arange(2)
        for i, (r, color) in enumerate([(BASE, C_BASE), (MAIN, C_FT), ("finetune_holdout_pos1", "#ea4335")]):
            vals = [res[r]["position_1_val"], res[r]["other_positions_val"]]
            bars = ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=LABELS[r], color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=8)
        ax.set_xticks(x, [f"Position 1 val episodes {g1}", f"Other positions ({len(rest)} val episodes)"])
        ax.set_ylabel("Action MAE (deg)")
        ax.set_title("Experiment B: generalization to an unseen cube position")
        ax.legend(fontsize=8)
        save(fig, "exp_b_generalization.png")
        summary["experiment_b"] = {"position_1_val_episodes": g1, "other_val_episodes": rest, "mae": res}
        table += ("\n\nExperiment B (action MAE, degrees):\n\n| Model | Position 1 val episodes (held-out position) "
                  "| Other val episodes |\n|---|---|---|\n" +
                  "\n".join(f"| {LABELS[r]} | {v['position_1_val']:.2f} | {v['other_positions_val']:.2f} |"
                            for r, v in res.items()))

    # ---------------- 8. seen vs unseen episodes
    seen = {r: load(r, "_train") for r in [BASE, MAIN]}
    if all(seen.values()):
        summary["seen_vs_unseen"] = {r: {"train_episodes_mae": seen[r][0]["mae"],
                                         "val_episodes_mae": runs[r][0]["mae"],
                                         "train_episodes_val_loss": seen[r][0]["val_loss"],
                                         "val_episodes_val_loss": runs[r][0]["val_loss"]} for r in seen}
        table += ("\n\nSeen (training) vs. unseen (validation) episodes:\n\n| Model | MAE on training episodes "
                  "| MAE on held-out episodes |\n|---|---|---|\n" +
                  "\n".join(f"| {LABELS[r]} | {v['train_episodes_mae']:.2f} | {v['val_episodes_mae']:.2f} |"
                            for r, v in summary["seen_vs_unseen"].items()))

    (M / "results_table.md").write_text(table + "\n", encoding="utf-8")
    write_json(summary, M / "results_summary.json")
    print(table)


if __name__ == "__main__":
    main()
