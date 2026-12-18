#!/usr/bin/env bash
# World-model experiment: features -> overfit check -> 4 runs (with/without actions x 2 seeds) -> report.
# Run after the SmolVLA queue (one GPU job at a time). The step count is fixed in configs/wm_*.json; it was
# chosen from a timing test (`--time-steps`) so that every run stays under 12 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
PY="${PY:-./.venv/python.exe}"; [ -x "$PY" ] || PY=./.venv/bin/python

[ -f data/features/dinov2_small_stride3.npy ] || $PY scripts/extract_features.py
$PY scripts/train_world_model.py --config configs/wm_actions_s0.json --overfit-check
for name in wm_actions_s0 wm_noactions_s0 wm_actions_s1 wm_noactions_s1; do
  echo "==== $name $(date '+%H:%M:%S')"
  $PY scripts/train_world_model.py --config "configs/$name.json"
done
$PY scripts/make_report.py
echo "WORLD MODEL DONE"
