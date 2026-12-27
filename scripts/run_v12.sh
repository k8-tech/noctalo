#!/bin/bash
# v0.12 short clips (scripts/make_clip_plan.py): ~1000 frames in 14-16 frame clips, walk -> feed from the floor / walk -> turn round,
# stalls 3 / 21 / 18 only, ring cameras at one height, natural solid coats, no rugs, face fix (NOCTA_NOSEFIX=1, default).
#   1) split the plan into chunks of 6 clips, render with 2 workers -> out/v12/chunk_XX (restartable: a chunk with motion_stats.json is skipped);
#      every frame also gets a 320 px head close-up in <chunk>/headcam/ (face QA)
#   2) pack datasets/noctalo22_v12 (split by whole clip), stats, contact / leg / head sheets
# Usage: caffeinate -dims scripts/run_v12.sh      Log: out/v12/run.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python; D=datasets/noctalo22_v12; mkdir -p out/v12 out/v12_plans/chunks; L=out/v12/run.log
export NOCTA_RUG_P=0 NOCTA_PLAIN_COAT=1 NOCTA_HEADCAM=1 NOCTA_NOSEFIX=1 NOCTA_COAT_SAT=0.8 NOCTA_HEAD_TAU=0.3
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a $L; }
log "START $(git rev-parse --short HEAD) $(git status --porcelain | wc -l | tr -d ' ') dirty files"
[ -f out/v12_plans/plan.json ] || $PY scripts/make_clip_plan.py out/v12_plans/plan.json >> $L
$PY - <<'EOF'
import json; p = json.load(open("out/v12_plans/plan.json"))
for k in range(0, len(p), 6): json.dump(p[k:k + 6], open(f"out/v12_plans/chunks/chunk_{k // 6 + 1:02d}.json", "w"), indent=1)
EOF
render_chunk() {
  f=$1; c=$(basename $f .json); n=${c#chunk_}; seed=$((5100 + 10#$n)); d=out/v12/$c
  if [ -f $d/motion_stats.json ]; then log "skip $c (done)"; return; fi
  log "render $c seed $seed"
  $PY src/gen.py $d 1 $seed --features all,stalls --stall-share 1 --lighting 1 --cctv 1 --mild 1 --motion $f > out/v12/$c.log 2>&1
  log "$c rc=$? $(grep -c '^SERIES seq' out/v12/$c.log) clips ok, $(grep -c 'SERIES FAILED' out/v12/$c.log) failed"
}
worker() { i=0; for f in out/v12_plans/chunks/chunk_*.json; do if [ $((i % 2)) -eq $1 ]; then render_chunk $f; fi; i=$((i+1)); done; }
if [ "$SKIP_RENDER" != "1" ]; then worker 0 & worker 1 & wait; fi
log "pack"
rm -rf $D
$PY scripts/pack_v09.py $D out/v12/chunk_* >> $L 2>&1
sed -i '' 's/# NOCTALO-22 v0.9 CCTV profile/# NOCTALO-22 v0.12 short clips: walk + feed \/ walk + turn (stalls 3, 21, 18; ring cameras at one height; natural coats)/' $D/data.yaml
cp out/v12_plans/plan.json $D/provenance/plan.json
NOCTA_D=$D $PY - <<'EOF' >> $L
import json, collections, glob, os
D = os.environ["NOCTA_D"]; m = json.load(open(f"{D}/meta.json"))
st = dict(frames={s: sum(1 for e in m if e["split"] == s) for s in ("train", "val_iid")}, clips={s: len({e["series"] for e in m if e["split"] == s}) for s in ("train", "val_iid")},
          activity=collections.Counter(e["activity"] for e in m), behaviour=collections.Counter(e["behaviour"] for e in m),
          night=sum(1 for e in m if e["night"]), stalls=collections.Counter(e["stall_preset"] for e in m), coats=collections.Counter(e["scene"]["horse"]["coat"] for e in m),
          rugs=sum(1 for e in m if e["scene"]["horse"].get("rug")), patterns=sum(1 for e in m if e["scene"]["horse"].get("pattern")),
          duplicates=sum(1 for e in m if e.get("duplicate_of")))
lq = [e["legqa"] for e in m if e.get("legqa")]
st["legqa"] = dict(frames=len(lq), max_stretch=max(q["max_stretch"] for q in lq), frames_bad=sum(1 for q in lq if q["bad"]))
rej = collections.Counter(); tries = collections.Counter()
for f in glob.glob("out/v12/chunk_*/motion_stats.json"):
    j = json.load(open(f)); tries.update(j["stats"])
    for k, v in j["rejects"].items(): rej.update(v)
st["render_stats"] = tries; st["rejects"] = rej
json.dump(st, open(f"{D}/dataset_stats.json", "w"), indent=1, default=dict); print(json.dumps(st, indent=1, default=dict))
EOF
mkdir -p $D/sheets $D/sheets_legs $D/sheets_head
for c in out/v12/chunk_*/; do c=${c%/}; for j in $c/clips/seq_*.json; do sid=$(basename $j .json)
  $PY scripts/tools/contact_sheet.py $c $D/sheets/$sid --sub raw --series $sid --cols 8 --per 16 --w 400 >> $L 2>&1
  $PY scripts/tools/leg_sheet.py "$c/raw/*/*.jpg" $c/truth $sid $D/sheets_legs/${sid}_legs.jpg --cols 8 --h 200 --meta $D/meta.json --title "v12 $sid legs" >> $L 2>&1
  $PY scripts/tools/headcam_sheet.py $c/headcam $sid $D/sheets_head/${sid}_head.jpg >> $L 2>&1; done; done
for s in train val_iid; do log "$s frames: $(ls $D/images/$s | wc -l)"; done
log "FINISHED"
