#!/usr/bin/env bash
# K3: evaluate every finished run + A (pose_v11m2) on the K3 eval sets, then print the summary table.
#   bash scripts/k3/eval_all.sh            # incremental: models already evaluated are skipped (EVAL_FORCE=1 to redo)
# Sets (datasets/k3_eval/*.jsonl, built on the Mac by scripts/k3/make_evalsets.py, shipped in the pack): real CCTV 76 frames,
# ext_real test, synthetic v11m2 val, Mu 2020 1,000, rendered walk demo, unlabelled Wyze clip.
# Output: runs/k3_eval/<run>.json, runs/k3_eval/SUMMARY.md (= what to paste back), runs/k3_logs/eval_all.log
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-$(pwd)/.venv/bin/python}"; DEVICE="${DEVICE:-0}"
mkdir -p runs/k3_logs runs/k3_eval
F=""; [ "${EVAL_FORCE:-0}" = 1 ] && F="--force"
"$PY" scripts/k3/eval_k3.py --device "$DEVICE" $F 2>&1 | tee -a runs/k3_logs/eval_all.log
"$PY" scripts/k3/summarize.py > runs/k3_eval/SUMMARY.md
cat runs/k3_eval/SUMMARY.md
