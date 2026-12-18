#!/usr/bin/env bash
# Full v2 pipeline, in order. Re-running skips stages whose outputs already exist.
#   HF_HUB_OFFLINE=0 bash scripts/run_pipeline.sh   # first run must be online (model + data download)
# The archived v1 runs used configs/v1/*.json with --split configs/split_v1.json; see docs/experiments.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
PY="${PY:-./.venv/python.exe}"; [ -x "$PY" ] || PY=./.venv/bin/python
export PY

# 0. Dataset report, cube-position groups, stratified split
[ -f outputs/metrics/dataset_report.json ] || "$PY" scripts/inspect_dataset.py
[ -f configs/position_groups.json ] || "$PY" scripts/detect_cube_positions.py
[ -f configs/split_v2.json ] || "$PY" scripts/make_split.py

# 1. References: pretrained model (zero-shot) and the two simple baselines, same frames and mask
[ -f outputs/metrics/v2_pretrained/eval_metrics.json ] || \
  "$PY" scripts/evaluate.py --checkpoint lerobot/smolvla_base --name v2_pretrained
[ -f outputs/metrics/v2_baseline_hold/eval_metrics.json ] || "$PY" scripts/baselines.py

# 2. SmolVLA fine-tuning: 10/20/40 episodes x seeds 1000/1001 (clean runs, evaluated, finalized)
bash scripts/run_v2.sh

# 3. World model: DINOv2 features -> overfit check -> with/without actions x 2 seeds -> report
bash scripts/run_world_model.sh
echo "PIPELINE DONE"
