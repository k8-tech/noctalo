#!/usr/bin/env bash
# K3 model ladder on one NVIDIA GPU (Linux). Resumable: a finished run (runs/k3/<X>_s<seed>/k3_run.json) is skipped, an
# interrupted one continues from its weights/last.pt. Run it again after any crash / reboot: it picks up where it stopped.
#   bash scripts/k3/train_all.sh                    # whole ladder
#   VARIANTS="B H_real" SEEDS="0" bash scripts/k3/train_all.sh
# Order: seed 0 of every variant first, then seed 1 of every variant, then seed 2 (a partial ladder is still a full comparison).
# Variant A = runs/pose_v11m2 (exists, eval only). Logs: runs/k3_logs/<run>.log, one line per run in runs/k3_logs/ladder.tsv.
# Env: PY (python), DEVICE (0), BATCH (64), WORKERS (16), CACHE (ram), MIN_FREE_GB (25), VARIANTS, SEEDS.
# BATCH 64 vs the recipe's 16: Ultralytics accumulates to nbs = 64 images per optimizer step either way, so the number of steps,
# the LR schedule and the weight decay are the same; only BatchNorm sees 64 instead of 16 images per batch.
set -u
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
DEVICE="${DEVICE:-0}"; BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-16}"; CACHE="${CACHE:-ram}"; MIN_FREE_GB="${MIN_FREE_GB:-25}"
VARIANTS="${VARIANTS:-B C D E F G H_common_synreal H_real H_syn}"
SEEDS="${SEEDS:-0 1 2}"
LOGD="$ROOT/runs/k3_logs"; mkdir -p "$LOGD"
TSV="$LOGD/ladder.tsv"; [ -f "$TSV" ] || printf "time\trun\tstatus\tminutes\n" > "$TSV"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGD/train_all.log"; }

log "start: variants [$VARIANTS] seeds [$SEEDS] device $DEVICE batch $BATCH workers $WORKERS cache $CACHE python $PY"
# views: symlink trees with absolute paths -> (re)build when missing or built on another machine
for X in $VARIANTS; do
  Y="datasets/k3_views/$X/data.yaml"
  if [ ! -f "$Y" ] || ! grep -q "^path: $ROOT/datasets/k3_views/$X\$" "$Y"; then
    log "build view $X"; "$PY" scripts/k3/build_views.py "configs/k3/variant_$X.yaml" >> "$LOGD/build_views.log" 2>&1 || { log "VIEW BUILD FAILED $X (see $LOGD/build_views.log)"; exit 1; }
  fi
done

for S in $SEEDS; do
  for X in $VARIANTS; do
    N="${X}_s${S}"; D="runs/k3/$N"
    if [ -f "$D/k3_run.json" ]; then log "skip $N (finished)"; continue; fi
    FREE=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
    if [ "${FREE:-0}" -lt "$MIN_FREE_GB" ]; then log "STOP: only ${FREE} GB free (< $MIN_FREE_GB GB)"; exit 2; fi
    R=""; [ -f "$D/weights/last.pt" ] && R=" (resume from last.pt)"
    log "train $N$R"; T0=$(date +%s)
    "$PY" scripts/k3/train_k3.py "configs/k3/variant_$X.yaml" --device "$DEVICE" --seed "$S" --batch "$BATCH" \
        --workers "$WORKERS" --cache "$CACHE" --resume >> "$LOGD/$N.log" 2>&1
    RC=$?; MIN=$(( ($(date +%s) - T0) / 60 ))
    if [ $RC -eq 0 ] && [ -f "$D/k3_run.json" ]; then ST=done; else ST="FAILED rc=$RC"; fi
    printf "%s\t%s\t%s\t%s\n" "$(date '+%F %T')" "$N" "$ST" "$MIN" >> "$TSV"
    log "$N: $ST, $MIN min"
    # keep disk small: drop the periodic epoch checkpoints of a finished run (best.pt / last.pt stay)
    [ "$ST" = done ] && rm -f "$D"/weights/epoch*.pt
  done
done
log "ladder finished"; column -t -s $'\t' "$TSV" | tail -40
