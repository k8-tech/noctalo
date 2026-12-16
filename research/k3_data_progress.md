# K3 data preparation: progress (2026-12-16 stopped on request, resumed and finished 2026-12-17)

Branch `k3/ablation-data` (= synth/v0.11m2-legs + origin/data/k3-converters). Plan: research/14 §3.

## Done
1. Merge + converter tests: 8/8 pass. Fix: maps default = configs/keypoint_maps_external.json (already near=right for Horse-30); old near=left map kept as `horse30_nearleft_old` in maps_extra.json (variant F only).
2. S37 extras in the rig code (`src/nocta_synth.py`: KPT_EXTRA, `_bind_extra`, `label_extra`; S22 path unchanged). `src/gen_motion.py` patched by `scripts/k3/patch_gen_motion.py` (truth37/ output, NOCTA_REPOSE37 re-pose mode).
   Re-pose of all 1112 v11m2 frames from the saved plans (generator f627e72 motion code): `scripts/k3/repose_s37.py`. Motion stats identical to the original runs in all 11 chunks.
   **S22 re-projection check PASSED**: max 0.42 px (median 0.0003 px), 0 visibility mismatches (research/k3_check_s22.json). All residuals > 0.1 px are frame f000 of a series (pose state before the first frame differs; < 0.5 px).
   Written: datasets/noctalo22_v11m2/labels_S15|S22|S29|S37, truth37/, views/S*, data_S*.yaml (labels_S22 byte-identical to labels/).
3. External real: `scripts/k3/build_ext_real.py` -> datasets/ext_real_v1 (APTv2 3,458 inst, AP-10K 217, Animal-Pose 960, Horse-30 7,896; splits by video / horse; labels_S*/masks_S*, instances.jsonl). Validator run, QA sheets in research/k3_qa/.
   Finding: of the 90 APTv2 "horse" boxes in non-horse videos, 30 (wolf-folder video28) ARE a real horse in a rug -> kept; 44 wildebeest, 15 deer, 1 unclear -> dropped by default (variant G keeps all 90). Sheet: research/k3_qa/qa_aptv2_nonhorse_video_boxes.jpg.
   AwA-Pose NOT used: AwA2 images not on the Mac, head-point overlay check impossible. Mu2020 kept out of real.
4. Masked loss `scripts/k3/masked_pose.py` (v=3 = not in schema; no coord, no visibility loss; survives augmentation; OKS ignores it). Unit tests scripts/k3/tests: 5/5 pass (zero gradient on masked ear channels; equal to stock without masks).
5. Configs configs/k3/variant_B..G.yaml, view builder `scripts/k3/build_views.py`, trainer `scripts/k3/train_k3.py` (50/50 MixSampler, draw_seed 0, head init by keypoint name).

## Done 2026-12-17 (overnight)
6. S37 overlay sheet research/k3_qa/sheet_s37_v11m2_12.jpg (12 frames, 9 activities, 7 night): anatomy OK, no definition change.
7. Views B-G built (datasets/k3_views/<X>); smoke B-G on MPS all finite; 4 trainer bugs fixed (head init for S15/S29/S37 was
   skipped by Ultralytics because the keypoint branch width depends on K). Tests 9/9.
8. Report: research/k3_data_report.md (counts, checks, QA, smoke, NVIDIA commands).

## Not done
- Real training (waits for an NVIDIA machine; commands in the report §5).
- AwA-Pose (AwA2 images missing); real stall GT for the new points.

## Resume (Mac, repo root)
```
.venv/bin/python scripts/k3/overlay_s37.py out/k3_repose/sheet_s37.jpg --n 12
for X in B C D E F G; do .venv/bin/python scripts/k3/build_views.py configs/k3/variant_$X.yaml; done
for X in B C D E F G; do .venv/bin/python scripts/k3/train_k3.py configs/k3/variant_$X.yaml --smoke --device mps; done
```
datasets/, out/ are gitignored: rebuild ext_real_v1 with `.venv/bin/python -I scripts/k3/build_ext_real.py`, synthetic sets need out/k3_repose (re-run `repose_s37.py run --jobs 4` ~20 min, then `check`, then `write_synth_sets.py`).
