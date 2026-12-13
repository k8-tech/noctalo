#!/bin/bash
# Overnight pipeline for the v0.10 series dataset (standing / walking only, 30-40 frame series, 70 % day / 30 % night):
#   1) render the series plan in chunks of 5 series (a chunk that already has its meta file is skipped, so the script can be restarted)
#   2) pack into datasets/noctalo22_v10s (split by whole series), contact sheets
#   3) train runs/pose_v10s (warm start from pose_v1), time budget = until DEADLINE minus 30 min for evaluation, at most MAX_H hours
#   4) evaluate the new model and the old pose_v1 on the same sets, write runs/pose_v10s/METRICS.md
# Usage: caffeinate -i scripts/run_overnight_v10s.sh [DEADLINE=08:30] [MAX_H=3.0]   Log: runs/pose_v10s/overnight.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python; DEADLINE=${1:-08:30}; MAX_H=${2:-3.0}
mkdir -p runs/pose_v10s out/v10s_plans out/v10s; L=runs/pose_v10s/overnight.log
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a $L; }
log "START deadline $DEADLINE max $MAX_H h"
[ -f out/v10s_plan.json ] || $PY scripts/make_series_plan.py out/v10s_plan.json 1000 1 >> $L
$PY - <<'EOF'
import json; p = json.load(open("out/v10s_plan.json"))
for k in range(0, len(p), 5): json.dump(p[k:k + 5], open(f"out/v10s_plans/chunk_{k // 5 + 1:02d}.json", "w"), indent=1)
EOF
for f in out/v10s_plans/chunk_*.json; do
  c=$(basename $f .json); n=${c#chunk_}; seed=$((2000 + 10#$n)); d=out/v10s/$c
  if ls $d/meta_series_*.json >/dev/null 2>&1; then log "skip $c (done)"; continue; fi
  log "render $c seed $seed"
  $PY src/gen.py $d 1 $seed --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --series $f > out/v10s/$c.log 2>&1
  log "$c rc=$? $(grep -c '^SERIES seq' out/v10s/$c.log) series ok, $(grep -c 'SERIES FAILED' out/v10s/$c.log) failed"
done
log "pack"
rm -rf datasets/noctalo22_v10s
$PY scripts/pack_v09.py datasets/noctalo22_v10s out/v10s/chunk_* >> $L 2>&1
sed -i '' 's/# NOCTALO-22 v0.9 CCTV profile/# NOCTALO-22 v0.10 series (standing \/ walking, CCTV profile)/' datasets/noctalo22_v10s/data.yaml
for s in train val_iid; do log "$s frames: $(ls datasets/noctalo22_v10s/images/$s | wc -l)"; done
mkdir -p datasets/noctalo22_v10s/sheets
for c in out/v10s/chunk_*; do for j in $c/clips/seq_*.json; do sid=$(basename $j .json)
  $PY scripts/tools/contact_sheet.py $c datasets/noctalo22_v10s/sheets/$sid --sub raw --series $sid --cols 8 --per 40 --w 320 >> $L 2>&1; done; done
H=$($PY -c "
import datetime as d; n=d.datetime.now(); t=d.datetime.combine(n.date(), d.time.fromisoformat('$DEADLINE'))
t = t + d.timedelta(days=1) if t < n - d.timedelta(hours=6) else t
print(round(max(0.5, min($MAX_H, (t - n).total_seconds() / 3600 - 0.5)), 2))")
log "train for $H h"
$PY scripts/train_v10s.py $H pose_v1 >> runs/pose_v10s/train.log 2>&1; rc=$?
n=0; while [ $rc -ne 0 ] && [ -f runs/pose_v10s/train/weights/last.pt ] && [ $n -lt 3 ]; do n=$((n+1)); log "train crash rc=$rc, resume #$n"; $PY scripts/train_v10s.py $H pose_v1 resume >> runs/pose_v10s/train.log 2>&1; rc=$?; done
log "train done rc=$rc"
log "eval new"; $PY scripts/eval_v10s.py runs/pose_v10s/train/weights/best.pt runs/pose_v10s/eval_new mps > runs/pose_v10s/eval_new.log 2>&1
log "eval base (pose_v1)"; $PY scripts/eval_v10s.py runs/pose_v1/train/weights/best.pt runs/pose_v10s/eval_base mps > runs/pose_v10s/eval_base.log 2>&1
$PY scripts/metrics_table.py runs/pose_v10s/eval_base/eval.json runs/pose_v10s/eval_new/eval.json > runs/pose_v10s/METRICS.md 2>> $L
log "FINISHED"
