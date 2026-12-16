# K3 data preparation: report (2026-12-17)

Branch `k3/ablation-data`. Plan: `research/14_keypoint_ablation_plan.md` §3. Step log: `research/k3_data_progress.md`.
Status: **data and training code ready for variants B–G; no real training run** (it waits for an NVIDIA machine).
Variant A = existing `runs/pose_v11m2` (synthetic only, S22).

## 1. What each variant trains on

All variants: synthetic train = v11m2 train (963 frames, 1 horse each), checkpoint selection on v11m2 val_iid (149 frames),
init from `runs/pose_v1/train/weights/best.pt` (YOLO26s-pose, S22), recipe of pose_v11m2 (54 epochs, close_mosaic 10,
640 px, batch 16, seed 0), 50/50 synthetic/real per epoch (all 963 synthetic + 963 real images drawn without replacement,
draw depends only on draw_seed and epoch, so B–E see the same real images in every epoch).

| Variant | Set (K) | Real train images / instances | Real val / test images | Difference |
|---|---|---|---|---|
| B | S22 (22) | 7,404 / 9,210 | 1,522 / 1,223 | + external real |
| C | S15 (15) | 7,404 / 9,210 | 1,522 / 1,223 | annotation set |
| D | S29 (29) | 7,404 / 9,210 | 1,522 / 1,223 | training set |
| E | S37 (37) | 7,404 / 9,210 | 1,522 / 1,223 | master set |
| F | S22 (22) | 7,404 / 9,210 | 1,522 / 1,223 | Horse-30 OLD map (near = left) |
| G | S22 (22) | 7,449 / 9,255 | 1,537 / 1,223 | APTv2 keeps all 90 non-horse-video boxes |

Real images per source and split (`datasets/ext_real_v1/split_summary.json`; splits by video for APTv2, by horse for Horse-30,
by image for AP-10K / Animal-Pose):

| Source | train img (inst) | val img (inst) | test img (inst) |
|---|---|---|---|
| APTv2 (horse) | 954 (2,519) | 163 (325) | 253 (614) |
| AP-10K (horse) | 140 (187) | 20 (30) | – |
| Animal-Pose (horse, + VOC2012) | 565 (759) | 79 (104) | 79 (97) |
| Horse-30 | 5,745 (5,745) | 1,260 (1,260) | 891 (891) |

Not used: AwA-Pose (AwA2 images are not on the Mac, so its head-point overlay check could not be done), Mu 2020 (synthetic).

Masked (v = 3, "source does not define this point") point slots in the S37 view (variant E): Horse-30 134,232,
APTv2 69,160, Animal-Pose 16,320, AP-10K 4,340.

**Risk to note before the runs:** Horse-30 is 78 % of the real train pool (5,745 / 7,404 images), with a uniform draw, so the
real half of every epoch is mostly Horse-30 (30 horses, outdoor, near side only, one camera style). If B is no better than A
on real stall frames, try a per-source balanced draw before concluding that external real data does not help
[ENGINEERING JUDGEMENT, not tested].

## 2. Synthetic S37 labels: re-projection check

All 1,112 v11m2 frames were re-posed from their saved motion plans (generator commit f627e72 motion code, no render)
and labelled with all 37 points (`scripts/k3/repose_s37.py`). Check of the 22 original points against the stored labels
(`research/k3_check_s22.json`): **passed**, max 0.42 px (frame seq_217_f000), median 0.0003 px, 0 visibility mismatches,
0 frames > 0.5 px. Residuals > 0.1 px are all frame f000 of a series (pose state before the first frame differs).
`labels_S22/` is byte-identical to the labels pose_v11m2 was trained on.

Visibility of the 15 new points over the 1,112 frames (v0 / v1 / v2), all cameras 2.4–3.5 m high, pitch about −35° to −60°:

| Point | v=1 share | Comment |
|---|---|---|
| neck_base | 2 % | |
| l/r_elbow | 61 / 65 % | far side and behind the forearm |
| l/r_tuber_coxae | 0 % | always visible: every camera looks down on the croup. Real low cameras would hide the far one |
| l/r_hind_fetlock, l/r_front_fetlock | 14–32 % | |
| l/r_ischium | 72 / 66 % | under the tail hair and on the far side |
| l/r_hind_heel | 35–39 % | |
| throat | 80 % | under the jaw from a high camera |
| mid_back | 21 % | behind the mane / neck in head-up poses |

## 3. QA

### 3.1 S37 anatomy on synthetic frames (task 1)
Sheet: `research/k3_qa/sheet_s37_v11m2_12.jpg` (12 frames, 12 series, all 9 activities: back, onspot, paw, point, shift,
sniff_walk, turn_fore, turn_haunch, walk; 7 night IR, 5 day; frames `seq_210_f019, seq_211_f007, seq_218_f027,
seq_212_f029, seq_207_f018, seq_231_f013, seq_228_f016, seq_205_f029, seq_229_f007, seq_201_f014, seq_230_f027,
seq_203_f024`). Earlier random sheet: `out/k3_repose/sheet_s37.jpg`.

I looked at every frame and also measured the rest-pose 3D positions on the rig (metres, horse ≈ 1.59 m at the withers):

| Point | Rest-pose position | Verdict |
|---|---|---|
| neck_base | 2 cm cranial of the shoulder joint, 21 cm above it; 0.36 along eye→tail base (PFERD neck root 0.29–0.32) | OK: root of the neck, mid-depth, just in front of the scapula |
| l/r_elbow | 8 cm caudal of the shoulder joint, 0.96 m high | OK: point of the elbow behind the forearm top |
| l/r_tuber_coxae | level with the croup point in length, 18 cm lateral (36 cm apart), 4.6 cm below the croup | OK, with a note: tuber coxae→ischium = 48 cm in 3D at about 34° slope (plausible pelvis). On the images it sits at the front-top corner of the haunch above the stifle. It may be a few cm caudal and the pair a bit narrow vs PFERD (50 cm apart); this is within the label noise for Horse-30 `Hip`, so I did not move it |
| l/r_ischium | 29 cm caudal of the hip joint, 31 cm below the croup, ±9.5 cm lateral | OK: point of the buttock |
| l/r_front_fetlock, l/r_hind_fetlock | joint centres 19 cm above the ground, 10–12 cm caudal of the hoof point | OK |
| l/r_hind_heel | back of the hind hoof, 4.7 cm high, 11 cm behind the hoof point | OK |
| throat | ventral angle of jaw and neck | OK on all frames (head up and head down) |
| mid_back | lowest point of the back, 0.40 of withers→croup | OK |

No definition change was needed, so no re-pose and no new S22 check.

Side finding (existing S22 point, not changed here): `withers` is v=1 in 54 % of frames (mane / neck occlusion from high
cameras). Worth a look when the S22 spec is next revised.

### 3.2 External real
Sheets: `research/k3_qa/qa_aptv2.jpg`, `qa_ap10k.jpg`, `qa_animal_pose.jpg`, `qa_horse30.jpg`; validator output
`research/k3_qa/validate_report.json`. Horse-30 near side = horse's RIGHT (default map `configs/keypoint_maps_external.json`);
the old near = left map is kept only for variant F.

### 3.3 APTv2: the 90 "horse" boxes in non-horse videos
Sheet `research/k3_qa/qa_aptv2_nonhorse_video_boxes.jpg`, list `datasets/ext_real_v1/aptv2_nonhorse_video_boxes.csv`.

| APTv2 folder | Shows | Boxes | Split | Default (B–F) | G |
|---|---|---|---|---|---|
| wolf (video28) | real horse in a rug | 30 | train | kept | kept |
| cheetah | wildebeest | 44 (29 train, 15 val) | train/val | dropped | kept |
| deer | deer | 15 | train | dropped | kept |
| cat | unclear | 1 | train | dropped | kept |

60 boxes dropped = 60 images dropped (one box each).

## 4. Smoke tests (task 2), Mac M4, MPS

`train_k3.py --smoke --device mps`: 1 epoch, 20 batches of 16 (320 images, 153 real), mosaic on, no AMP, then the
standard validation on v11m2 val_iid. Records: `runs/k3_smoke/<X>_smoke/k3_run.json`, logs `runs/k3_smoke/<X>.log`.

| Variant | Head init (points copied / new; branch width) | Loss finite | box / pose / kobj / rle, first → last batch | s/it |
|---|---|---|---|---|
| B | 22 / 0; 110 | yes | 1.17/4.63/0.24/5.12 → 1.63/5.21/0.33/6.86 | 2.2 |
| C | 13 / 2; 75 → 110 | yes | 1.34/4.07/0.32/7.60 → 2.03/4.16/0.45/8.41 | 2.0 |
| D | 22 / 7; 145 | yes | 1.20/6.85/0.37/10.23 → 1.70/7.10/0.43/9.64 | 6.0 |
| E | 22 / 15; 185 | yes | 1.41/8.28/0.45/13.15 → 1.86/8.16/0.49/10.67 | 8.2 |
| F | 22 / 0; 110 | yes | 1.16/4.60/0.25/5.10 → 1.89/5.37/0.39/7.45 | 2.2 |
| G | 22 / 0; 110 | yes | 1.22/4.69/0.31/5.16 → 2.02/5.43/0.43/7.53 | 8.6 |

Losses rise over 20 batches in every variant: expected (warm-up learning rate on a new, mixed data distribution); a smoke
test only checks that every variant loads, trains and validates. The s/it spread (2–8.6) is not a model property:
G has the same model as B and F. Probably MPS memory pressure on the 16 GB Mac (10.7 GB GPU memory in use) [GUESS, not
profiled]; do not use these numbers for planning.

Unit tests: `.venv/bin/python -m pytest -q scripts/k3/tests` → **9 passed** (5 masked-loss tests, 4 head-transfer tests).

### Bugs found and fixed
1. `build_views.py` / `train_k3.py` imported PyYAML, which the training venv does not have: configs are now read with
   PyYAML if present, else with Ultralytics' own YAML reader.
2. `K3Trainer.get_model` had the wrong keyword (`cfg_`); Ultralytics 8.4 calls it with `cfg=`.
3. Ultralytics 8.4 returns `loss_items` as a dict: the loss logger now handles both forms and records the loss names.
4. **Head init was wrong for C, D, E** (would have biased the ablation): the Pose26 keypoint branch width is
   max(ch/4, 5K) = 75 / 110 / 145 / 185 for S15 / S22 / S29 / S37, so Ultralytics' shape-matched loading skipped the whole
   keypoint branch (6 conv layers) for every set but S22, and the old row copy crashed. Now: S15 keeps the source width
   (110) and copies exactly; S29/S37 are widened function-preservingly (old channels copied, weights from new channels into
   old outputs set to 0). The shared points then give exactly the source model's outputs (max diff ≤ 1.2e-7, checked at
   every start, assert in code, test `scripts/k3/tests/test_head_transfer.py`). Consequence: C has a slightly wider branch
   than its K needs (110 instead of 75); D/E start from a model that predicts the 22 old points like pose_v1.
5. Smoke runs used `close_mosaic = 10` with 1 epoch, so mosaic (where masked points must survive) was never exercised;
   smoke now uses close_mosaic 0.

## 5. Running on an NVIDIA Linux machine

### Environment
```
python3.13 -m venv .venv && . .venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA wheel of the machine
pip install ultralytics==8.4.208 numpy pillow opencv-python pytest
```
Keep `ultralytics==8.4.208`: `masked_pose.py` patches its loss, augmentation and OKS internals. Check after install:
`python -m pytest -q scripts/k3/tests` (9 passed; the head test needs the checkpoint below).

### Data to copy (paths relative to the repo root; the views are symlink trees with absolute paths, so rebuild them there)
| Path | Size | Content |
|---|---|---|
| `datasets/noctalo22_v11m2/images/{train,val_iid}/` + `labels_S15/ labels_S22/ labels_S29/ labels_S37/` | ~0.12 GB | synthetic |
| `datasets/ext_real_v1/images/` + `instances.jsonl` + `manifest.csv` | ~1.4 GB | external real |
| `runs/pose_v1/train/weights/best.pt` | 24 MB | init |
| `configs/schema_candidates.json`, `configs/k3/` | in git | |

```
rsync -a --relative datasets/noctalo22_v11m2/images datasets/noctalo22_v11m2/labels_S15 datasets/noctalo22_v11m2/labels_S22 \
  datasets/noctalo22_v11m2/labels_S29 datasets/noctalo22_v11m2/labels_S37 datasets/ext_real_v1/images \
  datasets/ext_real_v1/instances.jsonl datasets/ext_real_v1/manifest.csv runs/pose_v1/train/weights/best.pt  <host>:<repo>/
```

### Commands (repo root, on the NVIDIA machine)
```
for X in B C D E F G; do python scripts/k3/build_views.py configs/k3/variant_$X.yaml; done
python scripts/k3/train_k3.py configs/k3/variant_B.yaml --smoke --device 0      # 1-minute check first
for X in B C D E; do python scripts/k3/train_k3.py configs/k3/variant_$X.yaml --device 0; done
for X in F G;     do python scripts/k3/train_k3.py configs/k3/variant_$X.yaml --device 0; done
# extra seeds for the two best + A/B:  --seed 1 / --seed 2 (run name <X>_s<seed>)
```
With ≥ 16 GB free RAM set `cache: ram` in the configs (about 8 GB for the real images at 640). Output:
`runs/k3/<X>_s0/` (Ultralytics run) + `k3_run.json` (config hash, commit, view summary, real draws per epoch, head init check).

### Expected time [ENGINEERING ESTIMATE, not measured on NVIDIA]
Epoch = 1,926 images = 121 batches of 16 + validation on 149 frames. On the Mac (MPS) the clean rate was 2.0–2.2 s/batch,
about 4.5 min/epoch, ≈ 4 h per 54-epoch run. On one RTX 4090 / A100-class GPU with 8 data workers I expect ~20–60 s/epoch
(the 1920×1080 APTv2/Horse-30 JPEG decoding with mosaic is likely the limit, not the GPU), so ≈ 20–55 min per run,
≈ 2–5 h for B–G with one seed and ≈ 6–15 h for 3 seeds each. Measure the first epoch of B and correct this.

## 6. Open points
- Real stall frames with GT for the new points: still none (plan §4: ≥ 150 frames with S15 + S29 extras; needs an annotator).
- AwA-Pose: blocked on AwA2 images (head-point check).
- Horse-30 dominance of the real pool (§1).
- Tuber coxae always v=2 in synthetic data because of camera height (§2): real side-wall cameras lower than ~2.4 m are not
  represented.

## 7. K3-H: common-point model + full ladder for the RTX 5090 (2026-12-17)

- Common set C (11 points labelled in every real source and in Mu 2020; rule, counts per source and the C14 / C15
  alternatives: `research/k3_common_points.md`, `configs/schema_common.json`, script `scripts/k3/common_points.py`):
  l/r eye, nose, l/r carpus, l/r front hoof, l/r hock, l/r hind hoof. Horse-30 labels the near (right) side only, so its
  l_eye stays masked. Stifles and elbows are defined everywhere but their mapping is approximate in 3 / 2 annotation
  schemes, so they are out. Mu 2020 left/right was checked on all 10,000 frames (correct).
- Synthetic C labels are projected from `labels_S37` (identical to the S22 labels for these points: 1,112 files, max diff 0).
- Variants (`configs/k3/variant_H_*.yaml`, same recipe as B–G): H_common_synreal (synthetic + real 50/50), H_real (real only,
  1,926 real images per epoch = same steps as B; checkpoint selection on real val), H_syn (synthetic only, = A restricted to C).
  Smoke on MPS (20 batches): all finite; head init copies all 11 points from pose_v1 (max diff 0).
- Trainer: `--resume` (continues the per-epoch real draws; tested by killing a run after epoch 1), `--batch/--workers/--cache`.
- Ladder + eval for the 5090: `scripts/k3/train_all.sh`, `eval_all.sh`, `eval_k3.py` (eval sets from `make_evalsets.py`:
  real CCTV 76, ext test, synthetic val, Mu 2020 1,000, walk demo, Wyze clip), `summarize.py`; venv `requirements_cuda.txt` +
  `check_env.py`; `pack_for_gpu.sh`; runbook `docs/K3_GPU_RUNBOOK.md`.
- eval_k3 reproduces REPORT_v11m2 for A on the 76 real frames: found 46/76, own PCK@0.05/0.1/0.2 = 0.234 / 0.464 / 0.647
  (report 0.240 / 0.465 / 0.647), hoof PCK@0.1 0.423 (0.423). On C: PCK@0.1 0.478.
