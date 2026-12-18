"""v2 report: build all v2 tables and plots from saved files (no model is run here).

Reads outputs/metrics/<run>/{run_status.json, eval_metrics.json, eval_predictions.npz} for the
SmolVLA runs and baselines, and outputs/metrics/wm_*/metrics.json for the world model. Only runs
whose run_status.json says "valid" (an uninterrupted clean attempt) are included; missing runs are
reported as missing, never filled in.

Writes outputs/metrics/results_v2.md, outputs/metrics/results_v2.json and outputs/plots/v2_*.png.
The v1 report is scripts/make_report_v1.py.

Usage:
    python scripts/make_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.common import PROJECT_ROOT, read_json, setup_logging, write_json  # noqa: E402

log = setup_logging()
M = PROJECT_ROOT / "outputs" / "metrics"
P = PROJECT_ROOT / "outputs" / "plots"
SEEDS = (1000, 1001)
SIZES = (10, 20, 40)
REFS = {"v2_baseline_hold": "Hold position (baseline)", "v2_baseline_mean": "Train-set mean action (baseline)",
        "v2_pretrained": "Pretrained SmolVLA (zero-shot)"}
WM = {"wm_noactions": "World model, no actions", "wm_actions": "World model, with actions"}
COLORS = {"v2_baseline_hold": "#e8710a", "v2_baseline_mean": "#9334e6", "v2_pretrained": "#9aa0a6", "ft": "#1a73e8"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})


def run_name(seed: int, n: int) -> str:
    return f"v2_s{seed}_ep{n}"


def load_eval(name: str) -> tuple[dict, dict] | None:
    mp, ap = M / name / "eval_metrics.json", M / name / "eval_predictions.npz"
    if not mp.exists() or not ap.exists():
        return None
    return read_json(mp), dict(np.load(ap))


def valid_run(name: str) -> bool:
    sp = M / name / "run_status.json"
    if not sp.exists():
        return False
    s = read_json(sp)
    ev = M / name / "eval_metrics.json"
    return s.get("status") == "valid" and ev.exists() and read_json(ev).get("checkpoint") == s.get("checkpoint")


def fmt(x, nd=2) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def per_position_mae(arr: dict, groups: dict) -> dict[int, float]:
    """MAE (degrees, over joints and valid steps) for the validation episodes of each cube position."""
    group_of = {e: int(g) for g, eps in groups.items() for e in eps}
    pos = np.array([group_of[int(e)] for e in arr["episode_index"]])
    err = np.abs(arr["pred"] - arr["target"]).mean(axis=2)  # (N, T)
    out = {}
    for g in sorted(set(pos)):
        m = (pos == g)[:, None] & arr["valid"]
        out[int(g)] = float(err[m].mean())
    return out


def save(fig, name: str) -> None:
    P.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(P / name, dpi=120)
    plt.close(fig)
    log.info("wrote %s", name)


def vla_section(groups: dict) -> tuple[list[str], dict]:
    lines, summary = [], {"refs": {}, "runs": {}, "means": {}, "missing": []}
    refs = {r: load_eval(r) for r in REFS}
    runs = {}
    for seed in SEEDS:
        for n in SIZES:
            name = run_name(seed, n)
            if valid_run(name):
                runs[name] = load_eval(name)
            else:
                summary["missing"].append(name)

    def row(label, m, n_train, extra=""):
        return (f"| {label} | {n_train} | {fmt(m.get('val_loss'), 3)} | {fmt(m['mse'], 1)} | {fmt(m['mae'])} | "
                f"{fmt(m['first_step_mae'])} | {fmt(m.get('normalized_mae'), 3)} |{extra}")

    lines += ["## SmolVLA action prediction (v2 split, 10 validation episodes, 2 per cube position)", "",
              "| Model | Train episodes | Val flow-matching loss | Action MSE | Action MAE (°) | First-step MAE (°) | Normalized MAE |",
              "|---|---|---|---|---|---|---|"]
    for r, label in REFS.items():
        if refs[r]:
            m = refs[r][0]
            n_train = "0" if r == "v2_pretrained" else ("40 (mean only)" if r.endswith("mean") else "–")
            lines.append(row(label, m, n_train))
            summary["refs"][r] = {k: m.get(k) for k in ("val_loss", "mse", "mae", "first_step_mae", "normalized_mae")}
    for n in SIZES:
        ms = []
        for seed in SEEDS:
            name = run_name(seed, n)
            if name in runs:
                m = runs[name][0]
                ms.append(m)
                lines.append(row(f"Fine-tuned, seed {seed}", m, n))
                summary["runs"][name] = {k: m.get(k) for k in ("val_loss", "mse", "mae", "first_step_mae", "normalized_mae")}
            else:
                lines.append(f"| Fine-tuned, seed {seed} | {n} | not run | | | | |")
        if len(ms) == 2:
            mean = {k: mean_or_none([m.get(k) for m in ms]) for k in ("val_loss", "mse", "mae", "first_step_mae", "normalized_mae")}
            spread = abs(ms[0]["mae"] - ms[1]["mae"])
            lines.append(row(f"**Fine-tuned, mean of 2 seeds**", mean, n, "") + f"")
            summary["means"][str(n)] = {**mean, "mae_seed_difference": spread}
    lines += ["", "MAE/MSE are in raw joint units (degrees; gripper in its own units), averaged over all 50 predicted "
              "steps and 6 joints, padded steps past the episode end excluded. The baselines are scored on exactly the "
              "same frames and mask.", ""]

    # per-position table
    lines += ["### MAE per cube position (°; 2 validation episodes per position)", "",
              "| Model | " + " | ".join(f"Pos {g}" for g in range(5)) + " |", "|---" * 6 + "|"]
    pos_summary = {}
    for r, label in REFS.items():
        if refs[r]:
            pp = per_position_mae(refs[r][1], groups)
            pos_summary[r] = pp
            lines.append(f"| {label} | " + " | ".join(fmt(pp.get(g)) for g in range(5)) + " |")
    for n in SIZES:
        pps = [per_position_mae(runs[run_name(s, n)][1], groups) for s in SEEDS if run_name(s, n) in runs]
        if pps:
            pp = {g: float(np.mean([p[g] for p in pps])) for g in range(5)}
            pos_summary[f"ft_{n}"] = pp
            tag = "mean of 2 seeds" if len(pps) == 2 else "1 seed"
            lines.append(f"| Fine-tuned, {n} episodes ({tag}) | " + " | ".join(fmt(pp[g]) for g in range(5)) + " |")
    summary["per_position"] = pos_summary
    lines.append("")

    # error vs. horizon table
    steps = [1, 8, 15, 22, 29, 36, 43, 50]
    lines += ["### MAE vs. step within the predicted chunk (°)", "",
              "| Model | " + " | ".join(str(s) for s in steps) + " |", "|---" * (len(steps) + 1) + "|"]
    hz_summary = {}
    for r, label in REFS.items():
        if refs[r] and "per_step_mae" in refs[r][0]:
            c = refs[r][0]["per_step_mae"]
            hz_summary[r] = [float(c[s - 1]) for s in steps]
            lines.append(f"| {label} | " + " | ".join(fmt(c[s - 1]) for s in steps) + " |")
    for n in SIZES:
        curves = [runs[run_name(s, n)][0]["per_step_mae"] for s in SEEDS if run_name(s, n) in runs]
        if curves:
            c = np.mean(curves, axis=0)
            hz_summary[f"ft_{n}"] = [float(c[s - 1]) for s in steps]
            tag = "mean of 2 seeds" if len(curves) == 2 else "1 seed"
            lines.append(f"| Fine-tuned, {n} episodes ({tag}) | " + " | ".join(fmt(c[s - 1]) for s in steps) + " |")
    summary["horizon_steps"] = steps
    summary["horizon_mae"] = hz_summary
    lines.append("")

    # run info
    lines += ["### Training runs (clean mode: never resumed)", "",
              "| Run | Seed | Train episodes | Valid attempt | Attempt wall-clock (min) | Total wall-clock incl. failed attempts (min) | Peak GPU memory (GB, torch allocated) | Interruptions | Git commit |",
              "|---|---|---|---|---|---|---|---|---|"]
    for seed in SEEDS:
        for n in SIZES:
            sp = M / run_name(seed, n) / "run_status.json"
            if not sp.exists():
                continue
            s = read_json(sp)
            intr = "; ".join(f"attempt {i['attempt']}: {i.get('reason') or ('OOM' if i.get('oom') else 'exit ' + str(i.get('exit_code')))}"
                             for i in s.get("interruptions", [])) or "none"
            lines.append(f"| {s['name']} | {s['seed']} | {s['num_train_episodes']} | {s.get('attempt')} ({s['status']}) | "
                         f"{fmt(s.get('attempt_wall_clock_s', 0) / 60, 1)} | {fmt(s.get('wall_clock_s_total', 0) / 60, 1)} | "
                         f"{fmt(s.get('peak_gpu_mem_gb_torch_allocated'))} | {intr} | {(s.get('git_commit') or '')[:7]}"
                         f"{' (dirty)' if s.get('git_dirty') else ''} |")
    lines.append("")

    # plots
    if runs:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for r in REFS:
            if refs[r]:
                ax.axhline(refs[r][0]["mae"], color=COLORS[r], ls="--", lw=1.5, label=REFS[r])
        for seed, marker in zip(SEEDS, ("o", "s")):
            pts = [(n, runs[run_name(seed, n)][0]["mae"]) for n in SIZES if run_name(seed, n) in runs]
            if pts:
                ax.scatter(*zip(*pts), color=COLORS["ft"], marker=marker, alpha=0.6, label=f"Fine-tuned, seed {seed}")
        means = [(n, summary["means"][str(n)]["mae"]) for n in SIZES if str(n) in summary["means"]]
        if means:
            ax.plot(*zip(*means), color=COLORS["ft"], lw=2, label="Fine-tuned, mean of 2 seeds")
        ax.set_xticks(SIZES)
        ax.set_xlabel("training episodes (balanced: 2 / 4 / 8 per cube position)")
        ax.set_ylabel("action MAE on validation (deg)")
        ax.set_ylim(bottom=0)
        ax.set_title("v2 data quantity: 3000 steps, 2 seeds")
        ax.legend(fontsize=8)
        save(fig, "v2_data_quantity.png")

        fig, ax = plt.subplots(figsize=(8, 4))
        keys = [k for k in ("v2_baseline_hold", "v2_pretrained", "ft_10", "ft_20", "ft_40") if k in pos_summary]
        width = 0.8 / len(keys)
        shades = {"ft_10": "#a8c7fa", "ft_20": "#5e97f6", "ft_40": "#1a73e8"}
        for i, k in enumerate(keys):
            ax.bar(np.arange(5) + (i - (len(keys) - 1) / 2) * width, [pos_summary[k][g] for g in range(5)], width,
                   color=COLORS.get(k, shades.get(k)), label=REFS.get(k, f"Fine-tuned, {k[3:]} episodes"))
        ax.set_xticks(range(5), [f"position {g}" for g in range(5)])
        ax.set_ylabel("action MAE (deg)")
        ax.set_title("Error per cube start position (2 validation episodes each)")
        ax.legend(fontsize=8)
        save(fig, "v2_per_position.png")

        fig, ax = plt.subplots(figsize=(6.5, 4))
        for r in ("v2_baseline_hold", "v2_pretrained"):
            if refs[r]:
                ax.plot(np.arange(1, 51), refs[r][0]["per_step_mae"], color=COLORS[r], label=REFS[r])
        for n, shade in ((10, "#a8c7fa"), (40, "#1a73e8")):
            curves = [runs[run_name(s, n)][0]["per_step_mae"] for s in SEEDS if run_name(s, n) in runs]
            if curves:
                ax.plot(np.arange(1, 51), np.mean(curves, axis=0), color=shade, label=f"Fine-tuned, {n} episodes (seed mean)")
        ax.set_xlabel("step within predicted chunk (30 fps)")
        ax.set_ylabel("MAE (deg)")
        ax.set_title("Error vs. prediction horizon")
        ax.legend(fontsize=8)
        save(fig, "v2_error_vs_horizon.png")
    return lines, summary


def wm_section() -> tuple[list[str], dict]:
    lines, summary = ["## World model (DINOv2 features, predict 0.5 s ahead)", ""], {}
    runs = {}
    for kind in WM:
        for seed in (0, 1):
            p = M / f"{kind}_s{seed}" / "metrics.json"
            if p.exists():
                runs[(kind, seed)] = read_json(p)
    if not runs:
        return lines + ["Not run.", ""], summary
    any_run = next(iter(runs.values()))
    cams = list(any_run["all"])
    for subset, title in (("all", "All validation samples"), ("high_motion", "High-motion validation samples")):
        thr = any_run["high_motion_threshold_deg"]
        n = any_run["num_val_samples"] if subset == "all" else any_run["num_high_motion_samples"]
        lines += [f"### {title} (n = {n}" + (f"; commanded motion > {thr:.2f}°, threshold = 75th percentile of training samples" if subset != "all" else "") + ")", "",
                  "| Camera | Model | Seed | MSE (model) | MSE (copy current features) | Skill vs. copy | MSE with shuffled actions | Shuffle increase |",
                  "|---|---|---|---|---|---|---|---|"]
        for cam in cams:
            for kind, label in WM.items():
                vals = []
                for seed in (0, 1):
                    if (kind, seed) not in runs:
                        lines.append(f"| {cam} | {label} | {seed} | not run | | | | |")
                        continue
                    d = runs[(kind, seed)][subset][cam]
                    vals.append(d)
                    lines.append(f"| {cam} | {label} | {seed} | {fmt(d['mse_model'], 4)} | {fmt(d['mse_copy'], 4)} | "
                                 f"{d['skill_vs_copy'] * 100:+.1f}% | {fmt(d.get('mse_shuffled'), 4)} | "
                                 f"{(d['shuffle_increase'] * 100 if 'shuffle_increase' in d else float('nan')):+.1f}% |".replace("+nan%", "–"))
                if vals:
                    mean = {k: mean_or_none([v.get(k) for v in vals]) for k in ("mse_model", "mse_copy", "skill_vs_copy", "mse_shuffled", "shuffle_increase")}
                    summary.setdefault(subset, {}).setdefault(cam, {})[kind] = {**mean, "num_seeds": len(vals),
                                                                                "skill_by_seed": [v["skill_vs_copy"] for v in vals]}
        lines.append("")
    lines += ["MSE is in raw DINOv2 feature units, averaged over the 64 pooled tokens and 384 dimensions of a camera. "
              "Skill vs. copy = 1 − MSE(model) / MSE(copy): positive means better than assuming nothing changes. "
              "Shuffle increase = MSE(shuffled actions) / MSE(model) − 1: positive means the model's prediction depends "
              "on the actions it is given.", ""]

    # plot: skill vs copy per camera, both subsets
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, subset in zip(axes, ("all", "high_motion")):
        if subset not in summary:
            continue
        x = np.arange(len(cams))
        bars = [("wm_noactions", "World model, no actions", "#9aa0a6", "skill_vs_copy"),
                ("wm_actions", "World model, with actions", "#1a73e8", "skill_vs_copy")]
        for i, (kind, label, color, key) in enumerate(bars):
            ys = [summary[subset][c].get(kind, {}).get(key) for c in cams]
            ax.bar(x + (i - 0.5) * 0.35, [100 * (y or 0) for y in ys], 0.35, color=color, label=label)
            for c_i, c in enumerate(cams):
                for s in summary[subset][c].get(kind, {}).get("skill_by_seed", []):
                    ax.scatter(c_i + (i - 0.5) * 0.35, 100 * s, color="k", s=10, zorder=3)
        shuf = [summary[subset][c].get("wm_actions", {}) for c in cams]
        ys = [100 * (1 - d["mse_shuffled"] / d["mse_copy"]) if d.get("mse_shuffled") else 0 for d in shuf]
        ax.scatter(x + 0.175, ys, marker="x", color="#d93025", s=50, zorder=4, label="with actions, shuffled at test")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, cams)
        ax.set_title("all validation samples" if subset == "all" else "high-motion samples")
    axes[0].set_ylabel("improvement over copy baseline (%)")
    axes[0].legend(fontsize=7)
    save(fig, "v2_world_model.png")
    return lines, summary


def main() -> None:
    groups = read_json(PROJECT_ROOT / "configs" / "position_groups.json")["groups"]
    head = ["# v2 results", "", "Generated by scripts/make_report.py from files in outputs/metrics/. "
            "All numbers are offline predictions on recorded demonstrations, not robot task success.", ""]
    vla_lines, vla = vla_section(groups)
    wm_lines, wm = wm_section()
    if vla["missing"]:
        head += [f"Runs not available (not run or not valid): {', '.join(vla['missing'])}.", ""]
    (M / "results_v2.md").write_text("\n".join(head + vla_lines + wm_lines) + "\n", encoding="utf-8")
    write_json({"vla": vla, "world_model": wm}, M / "results_v2.json")
    log.info("wrote results_v2.md and results_v2.json")


if __name__ == "__main__":
    main()
