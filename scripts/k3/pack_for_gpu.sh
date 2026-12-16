#!/usr/bin/env bash
# K3: build out/k3_pack/ = everything the NVIDIA box needs (code subset, data for all views, init weights, eval sets), with
# the same relative layout as this repo. Files are hard links to the repo files where possible (no extra disk on the Mac).
#   bash scripts/k3/pack_for_gpu.sh
# then (from the repo root on the Mac):
#   rsync -avP out/k3_pack/ bpa@192.168.50.21:/home/bpa/k8tech/horseAI/noctalo_k3/
# Views (datasets/k3_views) are NOT packed: they are symlink trees with Mac paths; train_all.sh rebuilds them on the box.
set -eu
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"; P="$ROOT/out/k3_pack"
[ -f datasets/k3_eval/real_cctv.jsonl ] || .venv/bin/python scripts/k3/make_evalsets.py
rm -rf "$P"; mkdir -p "$P"
L=(
  # code + configs
  scripts/k3/build_views.py scripts/k3/train_k3.py scripts/k3/masked_pose.py scripts/k3/eval_k3.py scripts/k3/summarize.py
  scripts/k3/check_env.py scripts/k3/common_points.py scripts/k3/train_all.sh scripts/k3/eval_all.sh scripts/k3/tests
  configs/schema_candidates.json configs/schema_common.json configs/keypoint_maps_external.json configs/k3
  requirements_cuda.txt docs/K3_GPU_RUNBOOK.md
  # synthetic v11m2: images + per-set labels (S37 also feeds set C) + meta
  datasets/noctalo22_v11m2/images/train datasets/noctalo22_v11m2/images/val_iid datasets/noctalo22_v11m2/meta.json
  datasets/noctalo22_v11m2/labels_S15 datasets/noctalo22_v11m2/labels_S22 datasets/noctalo22_v11m2/labels_S29 datasets/noctalo22_v11m2/labels_S37
  # external real
  datasets/ext_real_v1/images datasets/ext_real_v1/instances.jsonl datasets/ext_real_v1/manifest.csv datasets/ext_real_v1/split_summary.json
  # eval sets (jsonl + Mu 2020 JPEGs) and the images they point to
  datasets/k3_eval datasets/noctalo22/images/val datasets/noctalo22/labels/val
  # init (pose_v1, all variants) + variant A (eval only)
  runs/pose_v1/train/weights/best.pt runs/pose_v11m2/train/weights/best.pt
)
rsync -a --relative --copy-links --link-dest="$ROOT" "${L[@]}" "$P/"
# rendered walk demo (images + labels only) and the unlabelled Wyze clip
for s in out/demo_walk_render/s7*; do rsync -a --relative --link-dest="$ROOT" "$s/images" "$s/labels" "$P/"; done
rsync -a --relative --link-dest="$ROOT" real/images/val/day_wyze_*.jpg "$P/"
find "$P" -name __pycache__ -prune -exec rm -rf {} +
git rev-parse HEAD > "$P/PACK_COMMIT" 2>/dev/null || true
git status --porcelain | grep -q . && echo "dirty working tree at pack time" >> "$P/PACK_COMMIT" || true
# check: every eval image exists in the pack
python3 - "$P" <<'PY'
import json, glob, os, sys
P = sys.argv[1]; miss = 0
for f in glob.glob(f"{P}/datasets/k3_eval/*.jsonl"):
    for l in open(f):
        if not os.path.exists(os.path.join(P, json.loads(l)["image"])): miss += 1
print("eval images missing in pack:", miss); sys.exit(1 if miss else 0)
PY
echo "files: $(find "$P" -type f | wc -l | tr -d ' ')   total size: $(du -sh "$P" | cut -f1)"
echo "next (Mac, repo root):  rsync -avP out/k3_pack/ bpa@192.168.50.21:/home/bpa/k8tech/horseAI/noctalo_k3/"
