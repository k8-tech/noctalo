# NOCTALO-22 generator: how a dataset is made (v0.10)

This guide covers two things: how to run the generator, and what it does to each frame. It describes the CCTV profile, which is the
profile used for training data from v0.9 on. The older profiles (`--natural 1` and the v1 plan) still work and are described in
CHANGELOG.md.

## 1. Quick start

Run every command from the repository root on the Mac (Blender bpy 5.x in `.venv`, Cycles on the Metal GPU).

```bash
# 1. plan: 1000 frames in 10 chunks of 100, CCTV profile, held-out validation, 30 % reference box
.venv/bin/python src/make_plan.py out/v10_plans 1000 10 --profile cctv --chunk 100

# 2. render one chunk (repeat for plan_02 ... plan_10 with other seeds; chunks are independent and can run on several machines)
.venv/bin/python src/gen.py out/v10/chunk_01 100 1001 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --plan out/v10_plans/plan_01.json

# 3. pack the chunks into one dataset (images/labels/truth per split, data.yaml, provenance)
.venv/bin/python scripts/pack_v09.py out/v10/packed out/v10/chunk_*

# 4. video-like series: 20 consecutive frames at 5 fps, same scene / camera / horse
.venv/bin/python src/gen.py out/v10_series 1 1101 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --series 6,7
```

Before a long render, check the geometry and the image statistics:

```bash
.venv/bin/python src/gen.py out/v10_dry 60 1001 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --dry 1 --plan out/v10_plans/plan_01.json
.venv/bin/python scripts/tools/geom_stats.py out/v10/chunk_01 --fig out/geom.png
NOCTA_KEEP_LIN=1 ...gen.py...   then   .venv/bin/python scripts/tools/degrade_stats.py out/v10/chunk_01 --redevelop
```

Note: `--dry 1` boxes come from mesh vertices, while rendered boxes come from pixels. In v0.9 the dry-run median box area was about
1.6 times smaller than the rendered one, so final size checks must use a rendered chunk.

Speed: about 15 to 25 s per accepted frame at 1920×1080. That includes the relief bedding and about 2 to 3 rejected pose or placement
tries per frame.

## 2. Flags and environment variables

| flag / variable | meaning |
|---|---|
| `--cctv 1` | CCTV profile: building-fixed barrel-lens camera, IR-heavy light shares, CCTV output stage (`cctv_degrade.py`), realistic stalls |
| `--plan <json>` | per-frame plan from `make_plan.py` (stall, light, coat, pattern, behaviour, base pose or clip, lens, aspect, split) |
| `--dry 1` | geometry only: scene, horse and labels, no render |
| `--series 6,7` | the video-like series of `series.py` (ids 6 and 7 are the CCTV ones) |
| `NOCTA_REAL_SCENE=0` | turn the v0.10 realistic stalls off (they are on by default with `--cctv 1`) |
| `NOCTA_CLEAN=1` | skip the CCTV output stage (reference frames without noise, sharpening or JPEG) |
| `NOCTA_KEEP_LIN=1` | keep the scene-linear render, so the camera stage can be re-run offline |
| `NOCTA_BEDDING=straw` | force one bedding kind (straw, hay, soil, soil_hay, shavings) |

`make_plan.py --profile cctv` options:

| option | default | meaning |
|---|---|---|
| `--chunk` | 100 | frames per plan file |
| `--val-iid` | 0.05 | share of frames in the in-distribution validation split |
| `--val-ood` | 0.10 | share of frames in the held-out split (factors below are never in train) |
| `--clip-share` | 0.25 | share of frames that are a snapshot of an action clip instead of a base pose |
| `--ref-share` | 0.30 | share of train / val_iid frames in stall 26, the box rebuilt from the real camera frames |

Held-out factors (appear only in `val_ood`): stalls 4, 9, 13, 18, 23; lights day_aisle_door, art_mixed_day_lamp, twilight_dusk_blue;
coats brown, grey_flea, roan_red.

## 3. What happens to one frame

1. **Plan entry.** It fixes the stall template, light preset, coat and pattern, behaviour class, pose source, lens, aspect ratio and split.
2. **Stall** (`stalls.py`, `refstall.py`). This is one of 25 templates, or stall 26 (the reference box), built with real dimensions
   (3.6 to 4.5 m; the v0.10 CCTV profile scales templates by 1.05 to 1.3 and caps them at 5.6 m). It has walls, a door or exit, a
   window, a ceiling, neighbouring stalls with their own floors, and an aisle.
   - Since v0.10 the CCTV profile adds relief bedding (`bedding.py`): an uneven ground mesh with real straw or hay strands, wood
     shavings or soil clods. Rubber-mat floors are the exception.
   - Paint and floor colours are desaturated to the range of real stables.
   - Hay nets and hay piles appear less often.
3. **Camera** (`Stall.cctv_pose`, `variety.lens_camera`). The camera is mounted at 2.5 to 3.5 m in a corner (45 %) or above a wall
   (55 %), 5 to 25 cm in from the wall line.
   - It is aimed at the stall, not at the horse, so the horse can be small or near the frame edge.
   - Roll is about ±2°.
   - Lens "cctv": rectilinear plus barrel distortion r = f[(1-a)·tanθ + a·θ], HFOV 95 to 128°, a = 0.35 to 0.85. Cycles renders it
     with FISHEYE_LENS_POLYNOMIAL, and the labels are projected with the same polynomial (calib.py: worst error 0.35 px).
   - A fisheye circle is used in 8 % of frames. Aspect is 16:9 (75 %) or 4:3 (25 %).
4. **Light** (`lighting.py`). Shares of the 20 presets are about day 27 %, twilight 7 %, artificial 16 % and night 50 % (IR about
   42 %). Night IR is rendered greyscale with an IR-illuminator falloff.
5. **Horse** (`nocta_synth.build_horse_rig`, `variety.horse_look`, `coats.py`, `fur.py`). It uses one rigged mesh. Builds are pony,
   light, warmblood and draught (scale 0.78 to 1.16, width / length / height factors). There are 21 coats, 5 patterns, face and leg
   markings, mane and tail styles, fur states, and rugs (30 %).
6. **Pose** (`poses2/`). The pose is either a base pose (60 % blended with a neighbouring pose of the same group, 50 % mirrored,
   joint noise within the limits table, then placed on the floor and checked) or a snapshot of an action clip.
   - Base poses: 22 standing, 6 eating, 7 lying, 21 transition / movement and 6 unstable. The lists are in
     `poses2/base_poses.py`, and the behaviour class of each pose is in `behaviour.py`.
   - v0.10 lying: sternal poses lean about 12° onto one hip with both hind legs folded to the upper side, as real horses lie.
     Lateral poses have relaxed, slightly flexed legs on the bedding and the head flat. A sternal pose is never blended with a
     lateral one, and there are no rolling (legs-up) snapshots.
7. **Placement, distractors, props.** The horse is kept inside the stall, with a margin from the walls. Other content:
   - a neighbour horse behind the side wall (60 %), never labelled;
   - a person (30 %), inside or just outside the stall;
   - waterer, buckets, feeder trough, rug on the wall, halter, droppings.
8. **Labels** (`nocta_synth.label_horse`). There are 22 keypoints, with v=2 visible, v=1 in frame but occluded (by the horse itself,
   a wall, bars, a person) and v=0 outside the frame. The bbox comes from the visible horse pixels. Outputs per frame: a YOLO-pose
   line, `truth/<frame>.json` (true coordinates of all 22 points and the hidden reason), and meta (pose, behaviour, lying sub-type,
   split, camera, light, stall, horse look).
9. **Render and develop.** Cycles renders the scene-linear image. Then `lighting.develop` applies exposure, white balance, a tone
   curve and in-camera denoise.
10. **CCTV output stage** (`cctv_degrade.py`). It is calibrated to the statistics of real frames (E5: saturation, Laplacian
    variance, noise sigma, 8×8 blockiness). The steps are saturation, sensor noise, unsharp mask, JPEG with 4:2:0 subsampling and an
    on-screen date / camera name (85 %).
    - v0.10: colour noise σ is 2.5 to 7.5 (it was 3.5 to 9) and IR noise σ is 0.15 to 0.8.
    - 18 % of cameras are "clean": σ 0.6 to 2.2, mild sharpening, JPEG 88 to 96.
    - Stored images are JPEG q95, so the camera's own compression is not hidden under ours.
11. **Provenance.** `env_<seed>.json` (and `env_<seed>.diff` when the tree is dirty) records the git sha, branch, argv, package
    versions, Blender version and GPU. Always keep it with the dataset: the same seed gives a different frame in another generator
    version.

## 4. Output layout of one chunk

```
chunk_01/
  images/train/syn_1001_0000.jpg      final CCTV frame with everything outside the stall zone masked (what the model sees)
  raw/train/...                       same frame without the zone mask
  labels/train/syn_1001_0000.txt      YOLO-pose: class cx cy w h + 22 x (x y v)
  truth/syn_1001_0000.json            true 2D position of every keypoint, visibility, reason it is hidden
  overlay/...                         QA image: box, skeleton, visible / occluded points
  masks/...                           stall-zone mask
  meta_1001.json                      one record per frame (plan, pose, behaviour, camera, light, stall, horse)
  env_1001.json                       provenance
  clips/seq_06.json                   (series only) frame list, fps, segments
```

`scripts/pack_v09.py` merges chunks into `images/{train,val_iid,val_ood}`, `labels/...`, `truth/...`, `meta.json`, `data.yaml`
(val = val_iid; val_ood is a separate key) and `provenance/`.

## 5. Behaviour classes and quotas

The CCTV plan uses these quotas: feeding 25 %, resting 22 %, lying 20 % (30 % of lying is lateral), moving 10 %, unstable 15 %,
other 8 %. Classes follow Martin-Cirera et al. 2024; the pose-to-class table is `behaviour.py`. A single still of weight shifting looks
much like resting, so the per-frame label records what the pose was built as. Series frames carry the class of the clip at that frame.

## 6. QA checklist for a new batch

- `scripts/tools/geom_stats.py`: box area, centre and edge-touch against the real labelled frames (real median box area 0.118 of
  the frame).
- `scripts/tools/degrade_stats.py`: saturation, sharpness, noise and blockiness against E5.
- Overlay sheets: occluded legs marked v=1, nothing labelled outside the horse, no hooves in the floor, no half-rolled lying poses.
- `src/check_labels.py` and `CHECK_VIS=1` + `src/check_vis.py` for label consistency.

## 7. Series datasets (v0.10s: video-like training data)

A series is one scene, one camera and one horse, rendered as 30-40 consecutive frames at 5 fps. Series datasets are for training on
video-like data and for measuring temporal stability (jitter).

```
.venv/bin/python scripts/make_series_plan.py out/v10s_plan.json 1000 1          # ~30 series, 70 % day / 30 % night, 4 val series
caffeinate -i scripts/run_overnight_v10s.sh 09:30 2.5                           # render -> pack -> train -> eval, finishes by 09:30
```

- **Plan** (`make_series_plan.py <out.json> [frames] [seed] [--day 0.7] [--val 4] [--eat 0.15]`): only standing and walking behaviour.
  Six templates mix stand, walk, tail swish, head shake and head down at the floor (eat), for example stand / walk / stand or
  walk / stand / walk. Variety: every series gets its own stall template (all 26 are used before any repeats), coats cycle through
  all 21 before repeating, lights cycle through every preset of their day or night group, and camera mounts alternate between corner
  and wall. Place, heading, build, markings, rug and person are drawn per series by `gen.py`.
- **Split**: by whole series, never by frame. The val series (`split: val_iid`) only use stalls and coats that no train series uses.
- **Walking**: the walk animation plays at 0.6x speed (2.8 s per cycle, a slow walk in a stall with planted hooves) and may run past
  one cycle. Each frame takes the first turn that keeps the whole horse inside the stall: the preferred random turn of the segment,
  then sharper turns to both sides. If no turn fits, the series is drawn again. Stand and eat segments happen where the walk ended.
- **Render**: `gen.py <out> 1 <seed> ... --cctv 1 --series <plan.json>` (same flags as a normal CCTV chunk). The overnight script
  renders in chunks of 5 series, so a crash costs at most one chunk, and a restart skips the chunks that are already done.
- **Pack**: `scripts/pack_v09.py datasets/noctalo22_v10s out/v10s/chunk_*` gives `images/{train,val_iid}`, labels, truth,
  `meta.json` (with `series`, `frame`, `clip`, `behaviour`) and per-series contact sheets in `sheets/`.
- **Train**: `scripts/train_v10s.py <hours> [pose_v1|coco]`: yolo26s-pose, 640 px, batch 16, MPS. The default warm-starts from
  `runs/pose_v1` (already trained on NOCTALO-22 v1); `coco` starts from the plain Ultralytics checkpoint.
- **Evaluate**: `scripts/eval_v10s.py <weights> <out>` scores the held-out series (per series, per behaviour, day / night and jitter),
  the 100-frame v0.10 test set (standing frames only, and all frames) and the 85 real CCTV frames (day / night / wyze).
  `scripts/metrics_table.py <old eval.json> <new eval.json>` writes the side-by-side Markdown table.

Caveat: neighbouring frames of a series are nearly the same image, so 1000 series frames carry much less information than 1000
independent frames. Compare models on the real frames and the held-out series, not on the train loss.

## 8. Known limitations (v0.10)

- One mesh: shape variety only through builds; no foals.
- Clip transitions (lie_down / get_up) are hand-made, so hooves can slide.
- Drinking and eating are not tied to the bucket or feeder position.
- Colours are still not validated against real photos of each coat.
- Lying poses were rebuilt by eye from anatomy, so they need a check against real lying frames.
- Series walking turns the whole body while the legs play a straight walk cycle, so hooves slide a little on sharp turns; at the end
  of a walk the legs jump to the stand pose in one frame.
