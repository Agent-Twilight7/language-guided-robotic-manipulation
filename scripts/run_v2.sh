#!/usr/bin/env bash
# v2 queue: clean runs, one GPU job at a time. For each config: train (clean mode) -> evaluate ->
# verify -> delete training state. Safe to re-run: finished stages are skipped based on
# run_status.json and eval files that match the run's checkpoint.
#
#   bash scripts/run_v2.sh                       # the six v2 runs
#   bash scripts/run_v2.sh v2_smoke_test         # just the named configs
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
PY="${PY:-./.venv/python.exe}"; [ -x "$PY" ] || PY=./.venv/bin/python

RUNS=("$@")
[ ${#RUNS[@]} -gt 0 ] || RUNS=(v2_s1000_ep40 v2_s1000_ep10 v2_s1000_ep20 v2_s1001_ep40 v2_s1001_ep10 v2_s1001_ep20)

for name in "${RUNS[@]}"; do
  echo "==== $name  $(date '+%H:%M:%S')"
  $PY scripts/check_run.py disk || { echo "STOP: less than 10 GB free disk"; exit 2; }
  $PY scripts/train.py --config "configs/$name.json" || { echo "STOP: $name training failed"; exit 3; }
  ckpt=$($PY scripts/check_run.py checkpoint --name "$name")
  if ! $PY scripts/check_run.py evaluated --name "$name"; then
    extra=()
    [ "$name" = v2_smoke_test ] && extra=(--max-samples 16)
    $PY scripts/evaluate.py --checkpoint "$ckpt" --name "$name" "${extra[@]}" > "outputs/metrics/$name/eval.log" 2>&1 \
      || { echo "STOP: $name evaluation failed"; exit 4; }
  fi
  if [ "$name" = v2_s1000_ep40 ]; then
    $PY scripts/check_run.py sanity --name "$name" || { echo "STOP: first run failed the sanity check"; exit 5; }
  fi
  $PY scripts/finalize_run.py --name "$name" || { echo "STOP: $name could not be finalized"; exit 6; }
  echo "==== $name done  $(date '+%H:%M:%S')"
done
echo "V2 QUEUE DONE"
