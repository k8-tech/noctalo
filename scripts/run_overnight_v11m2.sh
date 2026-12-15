#!/bin/bash
# v0.11m2 = v0.11m with rigid-bone legs (no IK stretch, reach-limited feet, fore column / scapula / trunk drop solver, uniform build scale,
# hard leg QA in gen_motion.py). SAME plans, chunk seeds and stalls as v0.11m (out/v11m_plans/chunks/chunk_XX.json, seed 3000 + XX), so
# the only intended change is the legs (motion tries that break the leg QA are re-planned, so the accepted motion can differ).
#   1) render chunks with 2 workers -> out/v11m2/chunk_XX (restartable: a chunk with motion_stats.json is skipped)
#   2) pack datasets/noctalo22_v11m2 (split by whole series), legs_moving slice, contact / motion / leg close-up sheets
#   3) train runs/pose_v11m2 (scripts/train_v11m2.py = the pose_v11m recipe), resume on crash
#   4) eval pose_v1 / v10s / v11m / v11m2 on the v11m2 val (+ train split of v11m2) and on the old v11m val
# Usage: caffeinate -dims scripts/run_overnight_v11m2.sh      Log: runs/pose_v11m2/overnight.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python; L=runs/pose_v11m2/overnight.log; D=datasets/noctalo22_v11m2; mkdir -p runs/pose_v11m2 out/v11m2
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a $L; }
log "START $(git rev-parse --short HEAD) $(git status --porcelain | wc -l | tr -d ' ') dirty files"
render_chunk() {
  f=$1; c=$(basename $f .json); n=${c#chunk_}; seed=$((3000 + 10#$n)); d=out/v11m2/$c
  if [ -f $d/motion_stats.json ]; then log "skip $c (done)"; return; fi
  log "render $c seed $seed"
  $PY src/gen.py $d 1 $seed --features all,stalls --stall-share 1 --lighting 1 --cctv 1 --mild 1 --motion $f > out/v11m2/$c.log 2>&1
  log "$c rc=$? $(grep -c '^SERIES seq' out/v11m2/$c.log) series ok, $(grep -c 'SERIES FAILED' out/v11m2/$c.log) failed"
}
worker() { i=0; for f in out/v11m_plans/chunks/chunk_*.json; do if [ $((i % 2)) -eq $1 ]; then render_chunk $f; fi; i=$((i+1)); done; }
if [ "$SKIP_RENDER" != "1" ]; then worker 0 & worker 1 & wait; fi
log "pack"
rm -rf $D
$PY scripts/pack_v09.py $D out/v11m2/chunk_* >> $L 2>&1
sed -i '' 's/# NOCTALO-22 v0.9 CCTV profile/# NOCTALO-22 v0.11m2 motion series, rigid-bone legs (3 stalls, ring cameras, mild CCTV)/' $D/data.yaml
cp out/v11m_plans/full.json $D/provenance/plan_full.json
NOCTA_D=$D $PY - <<'EOF' >> $L
import json, collections, glob, os
D = os.environ["NOCTA_D"]; m = json.load(open(f"{D}/meta.json"))
lv = [e["image"] for e in m if e["split"] == "val_iid" and e.get("legs_moving")]
open(f"{D}/slice_legs_moving_val.txt", "w").write("\n".join(lv) + "\n")
st = dict(frames={s: sum(1 for e in m if e["split"] == s) for s in ("train", "val_iid")}, series={s: len({e["series"] for e in m if e["split"] == s}) for s in ("train", "val_iid")},
          legs_moving_val=len(lv), legs_moving_all=sum(1 for e in m if e.get("legs_moving")), activity=collections.Counter(e["activity"] for e in m),
          behaviour=collections.Counter(e["behaviour"] for e in m), support=collections.Counter(e["support"] for e in m),
          night=sum(1 for e in m if e["night"]), stalls=collections.Counter(e["stall_preset"] for e in m), coats=len({e["scene"]["horse"]["coat"] for e in m}),
          duplicates=sum(1 for e in m if e.get("duplicate_of")))
lq = [e["legqa"] for e in m if e.get("legqa")]
st["legqa"] = dict(frames=len(lq), max_stretch=max(q["max_stretch"] for q in lq), frames_stretch_gt1pct=sum(1 for q in lq if q["max_stretch"] > 0.01),
                   frames_bad=sum(1 for q in lq if q["bad"]), hoof_gap_min=min(q["hoof_gap"] for q in lq), cannon_gap_min=min(q["cannon_gap"] for q in lq),
                   angle_min={j: min(q["ang"][j] for q in lq) for j in lq[0]["ang"]}, angle_max={j: max(q["ang"][j] for q in lq) for j in lq[0]["ang"]})
rej = collections.Counter(); tries = collections.Counter()
for f in glob.glob("out/v11m2/chunk_*/motion_stats.json"):
    j = json.load(open(f)); tries.update(j["stats"])
    for k, v in j["rejects"].items(): rej.update(v)
st["render_stats"] = tries; st["rejects"] = rej
json.dump(st, open(f"{D}/dataset_stats.json", "w"), indent=1); print(json.dumps(st, indent=1))
EOF
mkdir -p $D/sheets $D/sheets_legs
for c in out/v11m2/chunk_*/; do c=${c%/}; for j in $c/clips/seq_*.json; do sid=$(basename $j .json)
  $PY scripts/tools/contact_sheet.py $c $D/sheets/$sid --sub raw --series $sid --cols 8 --per 40 --w 320 >> $L 2>&1
  $PY scripts/tools/motion_sheet.py $c $sid $D/sheets/${sid}_motion.jpg --cols 10 --h 200 >> $L 2>&1
  $PY scripts/tools/leg_sheet.py "$c/raw/*/*.jpg" $c/truth $sid $D/sheets_legs/${sid}_legs.jpg --cols 9 --h 200 --meta $D/meta.json --title "v11m2 $sid legs" >> $L 2>&1; done; done
for s in train val_iid; do log "$s frames: $(ls $D/images/$s | wc -l)"; done
[ "$SKIP_TRAIN" = "1" ] && { log "SKIP_TRAIN"; exit 0; }
log "train 54 epochs"
$PY scripts/train_v11m2.py 54 >> runs/pose_v11m2/train.log 2>&1; rc=$?
n=0; while [ $rc -ne 0 ] && [ -f runs/pose_v11m2/train/weights/last.pt ] && [ $n -lt 3 ]; do n=$((n+1)); log "train crash rc=$rc, resume #$n"; $PY scripts/train_v11m2.py resume >> runs/pose_v11m2/train.log 2>&1; rc=$?; done
log "train done rc=$rc"
M="pose_v1=runs/pose_v1/train/weights/best.pt pose_v10s=runs/pose_v10s/train/weights/best.pt pose_v11m=runs/pose_v11m/train/weights/best.pt pose_v11m2=runs/pose_v11m2/train/weights/best.pt"
log "eval on v11m2 val"
NOCTA_EVAL_D=$D $PY scripts/eval_v11m.py runs/pose_v11m2/eval $M --train-val pose_v11m2 > runs/pose_v11m2/eval.log 2>&1; log "eval rc=$?"
log "eval on old v11m val"
$PY scripts/eval_v11m.py runs/pose_v11m2/eval_on_v11m $M > runs/pose_v11m2/eval_on_v11m.log 2>&1; log "eval rc=$?"
log "FINISHED"
