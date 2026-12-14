#!/bin/bash
# Overnight pipeline for the v0.11m motion dataset (continuous realistic motion, 3 stall templates, ring cameras, mild CCTV degradation):
#   1) render the plan out/v11m_plans/full.json in chunks of 3 series with 2 workers (a chunk that has its clips already is skipped: restartable)
#   2) pack into datasets/noctalo22_v11m (split by whole series), legs_moving slice list, contact sheets + motion sheets per series
#   3) train runs/pose_v11m: 54 epochs (last 10 without mosaic), warm start from pose_v1 (scripts/train_v11m.py); resume on a crash
#   4) evaluate pose_v1, pose_v10s, pose_v11m (scripts/eval_v11m.py) incl. val on the v0.11m train split for pose_v11m
# Usage: caffeinate -i scripts/run_overnight_v11m.sh      Log: runs/pose_v11m/overnight.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python; L=runs/pose_v11m/overnight.log; mkdir -p runs/pose_v11m out/v11m out/v11m_plans/chunks
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a $L; }
log "START"
[ -f out/v11m_plans/full.json ] || $PY scripts/make_motion_plan.py out/v11m_plans/full.json >> $L
$PY - <<'EOF'
import json; p = json.load(open("out/v11m_plans/full.json"))
for k in range(0, len(p), 3): json.dump(p[k:k + 3], open(f"out/v11m_plans/chunks/chunk_{k // 3 + 1:02d}.json", "w"), indent=1)
EOF
render_chunk() {
  f=$1; c=$(basename $f .json); n=${c#chunk_}; seed=$((3000 + 10#$n)); d=out/v11m/$c
  if [ -f $d/motion_stats.json ]; then log "skip $c (done)"; return; fi
  log "render $c seed $seed"
  $PY src/gen.py $d 1 $seed --features all,stalls --stall-share 1 --lighting 1 --cctv 1 --mild 1 --motion $f > out/v11m/$c.log 2>&1
  log "$c rc=$? $(grep -c '^SERIES seq' out/v11m/$c.log) series ok, $(grep -c 'SERIES FAILED' out/v11m/$c.log) failed"
}
worker() { i=0; for f in out/v11m_plans/chunks/chunk_*.json; do if [ $((i % 2)) -eq $1 ]; then render_chunk $f; fi; i=$((i+1)); done; }
worker 0 & worker 1 & wait
log "pack"
rm -rf datasets/noctalo22_v11m
$PY scripts/pack_v09.py datasets/noctalo22_v11m out/v11m/chunk_* >> $L 2>&1
sed -i '' 's/# NOCTALO-22 v0.9 CCTV profile/# NOCTALO-22 v0.11m motion series (3 stalls, ring cameras, mild CCTV)/' datasets/noctalo22_v11m/data.yaml
cp out/v11m_plans/full.json datasets/noctalo22_v11m/provenance/plan_full.json
$PY - <<'EOF' >> $L
import json, collections, glob
m = json.load(open("datasets/noctalo22_v11m/meta.json")); D = "datasets/noctalo22_v11m"
lv = [e["image"] for e in m if e["split"] == "val_iid" and e.get("legs_moving")]
open(f"{D}/slice_legs_moving_val.txt", "w").write("\n".join(lv) + "\n")
st = dict(frames={s: sum(1 for e in m if e["split"] == s) for s in ("train", "val_iid")}, series={s: len({e["series"] for e in m if e["split"] == s}) for s in ("train", "val_iid")},
          legs_moving_val=len(lv), legs_moving_all=sum(1 for e in m if e.get("legs_moving")), activity=collections.Counter(e["activity"] for e in m),
          behaviour=collections.Counter(e["behaviour"] for e in m), support=collections.Counter(e["support"] for e in m),
          night=sum(1 for e in m if e["night"]), stalls=collections.Counter(e["stall_preset"] for e in m), coats=len({e["scene"]["horse"]["coat"] for e in m}),
          duplicates=sum(1 for e in m if e.get("duplicate_of")))
rej = collections.Counter(); tries = collections.Counter()
for f in glob.glob("out/v11m/chunk_*/motion_stats.json"):
    j = json.load(open(f)); tries.update(j["stats"])
    for k, v in j["rejects"].items(): rej.update(v)
st["render_stats"] = tries; st["rejects"] = rej
json.dump(st, open(f"{D}/dataset_stats.json", "w"), indent=1); print(json.dumps(st, indent=1))
EOF
mkdir -p datasets/noctalo22_v11m/sheets
for c in out/v11m/chunk_*/; do c=${c%/}; for j in $c/clips/seq_*.json; do sid=$(basename $j .json)
  $PY scripts/tools/contact_sheet.py $c datasets/noctalo22_v11m/sheets/$sid --sub raw --series $sid --cols 8 --per 40 --w 320 >> $L 2>&1
  $PY scripts/tools/motion_sheet.py $c $sid datasets/noctalo22_v11m/sheets/${sid}_motion.jpg --cols 10 --h 200 >> $L 2>&1; done; done
for s in train val_iid; do log "$s frames: $(ls datasets/noctalo22_v11m/images/$s | wc -l)"; done
log "train 54 epochs"
$PY scripts/train_v11m.py 54 >> runs/pose_v11m/train.log 2>&1; rc=$?
n=0; while [ $rc -ne 0 ] && [ -f runs/pose_v11m/train/weights/last.pt ] && [ $n -lt 3 ]; do n=$((n+1)); log "train crash rc=$rc, resume #$n"; $PY scripts/train_v11m.py resume >> runs/pose_v11m/train.log 2>&1; rc=$?; done
log "train done rc=$rc"
log "eval"
$PY scripts/eval_v11m.py runs/pose_v11m/eval pose_v1=runs/pose_v1/train/weights/best.pt pose_v10s=runs/pose_v10s/train/weights/best.pt \
    pose_v11m=runs/pose_v11m/train/weights/best.pt pose_v11m_last=runs/pose_v11m/train/weights/last.pt --train-val pose_v11m > runs/pose_v11m/eval.log 2>&1
log "eval rc=$?"
log "FINISHED"
