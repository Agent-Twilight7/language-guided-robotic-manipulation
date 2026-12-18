#!/usr/bin/env bash
# Full experiment pipeline, in order. Re-running skips stages whose outputs already exist.
#   bash scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# Everything (model, dataset, tokenizer) is in the local HF cache after the first run; offline mode
# avoids failures from transient network timeouts. Unset it for the very first run.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
PY="${PYTHON:-./.venv/python.exe}"
[ -x "$PY" ] || PY=python

# 0. Dataset inspection report and plots
[ -f outputs/metrics/dataset_report.json ] || "$PY" scripts/inspect_dataset.py

# 1. Pretrained baseline on the held-out episodes (and on training episodes, for the seen/unseen gap)
[ -f outputs/metrics/baseline_pretrained/eval_metrics.json ] || \
  "$PY" scripts/evaluate.py --checkpoint lerobot/smolvla_base --name baseline_pretrained

# 2. Fine-tuning runs: 100% / 50% / 25% of the training episodes (Experiment A), and a run with
#    cube position 1 removed from training (Experiment B). Everything else identical.
#    train.py skips finished runs and resumes interrupted ones from their last checkpoint.
[ -f configs/position_groups.json ] || "$PY" scripts/detect_cube_positions.py
for run in finetune_data100 finetune_data50 finetune_data25 finetune_holdout_pos1; do
  "$PY" scripts/train.py --config "configs/${run}.json"
  [ -f "outputs/metrics/${run}/eval_metrics.json" ] || \
    "$PY" scripts/evaluate.py --checkpoint "outputs/checkpoints/${run}/checkpoints/last/pretrained_model" --name "$run"
  # validation loss of every checkpoint (skips checkpoints already in val_curve.json)
  "$PY" scripts/evaluate.py --run-dir "outputs/checkpoints/${run}" --name "$run" --loss-only
done

# 3. Seen vs. unseen episodes for the main model (train-split episodes, same stride)
[ -f outputs/metrics/finetune_data100/eval_metrics_train.json ] || \
  "$PY" scripts/evaluate.py --checkpoint outputs/checkpoints/finetune_data100/checkpoints/last/pretrained_model \
    --name finetune_data100 --subset train --frame-stride 40
[ -f outputs/metrics/baseline_pretrained/eval_metrics_train.json ] || \
  "$PY" scripts/evaluate.py --checkpoint lerobot/smolvla_base --name baseline_pretrained --subset train --frame-stride 40

# 4. Plots + results table
"$PY" scripts/make_report.py
echo "PIPELINE DONE"
