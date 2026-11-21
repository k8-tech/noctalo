#!/bin/bash
# Dataset v1 render, resumable: chunks of 100 frames, seeds 101..109 = train, 201 = val. Re-run to continue; finished chunks (meta file present) are skipped.
cd "$(dirname "$0")/.."; PY=.venv/bin/python
for c in 1 2 3 4 5 6 7 8 9 10; do
  if [ $c -le 9 ]; then seed=$((100+c)); else seed=201; fi
  d=out/v1/chunk_$(printf %02d $c)
  [ -f $d/meta_$seed.json ] && continue
  rm -rf $d; mkdir -p out/v1
  vis=crop; { [ $c -eq 1 ] || [ $c -eq 10 ]; } && vis=1
  CHECK_VIS=$vis $PY src/gen.py $d 100 $seed --features all,stalls,crops --stall-share 1 --crop-share 0.3 --pose-source mix --lighting 1 --plan out/v1_plans/plan_$(printf %02d $c).json > out/v1/chunk_$(printf %02d $c).log 2>&1
  echo "chunk $c seed $seed done $(date)" >> out/v1/progress.log
done
echo ALL DONE $(date) >> out/v1/progress.log
