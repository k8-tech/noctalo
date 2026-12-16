# v0.11m2: rigid-bone legs (fix of the "plasticine legs" of v0.11m)

Branch `synth/v0.11m2-legs` (from main 84a05a1). Not pushed, not merged.

## 1. Problem
Lex's review of `datasets/noctalo22_v11m` (frames seq_208_f004, seq_209_f026, seq_212_f010, seq_212_f030): during motion the legs
stretch like plasticine; cannon / forearm / gaskin long and thin, a front leg reaching far forward, a hind leg much longer than the
others. Horse leg bones never change length, so these frames are anatomically impossible and teach the pose model wrong limb geometry.

## 2. Cause (measured, not assumed)
Tools: `research/legs_fix/inspect_rig.py`, `inspect_cannon.py`, `test_stretch.py`, `test_aniso.py`; per-frame measurement `src/legqa.py`.

1. **IK stretch was on.** The Rigify limb parents (`upper_arm_parent.L/R`, `thigh_parent.L/R`) carry `IK_Stretch = 1.0` (rig default; the
   code only ever set `IK_FK`), and the MCH IK solver bones have `ik_stretch = 0.1` with `use_stretch` on the IK constraints. When a
   planted hoof was further away than the leg can reach, the chain stretched instead of stopping. Pulling a foot control 0.45 m:
   stretch 20.7 % with the defaults, 4.4 % with `IK_Stretch = 0` only, 0 % for the upper chain with both off.
2. **The planner allowed out-of-reach hooves.** `motion.py` re-stepped a planted hoof only when it was > 0.42 m from home AND all four
   hooves were planted, which never happens in a walk (2-3 hooves down), so the body walked away from planted hooves. Stride was
   0.9-1.45 m (stance sweep up to ±0.45 m), while this rig's fore leg is a straight column at rest (99.5 % of its length).
3. **The fore cannon did not follow the leg.** The rig's helper that tilts the cannon with the leg (`DAMPED_TRACK` on
   `MCH-forefoot_track`) was switched off in v0.10 (it turned the cannon 56° at rest in this Blender version). With the cannon locked
   vertical to the pastern, a hoof ahead of / behind the shoulder made the carpus bend backwards (hyper-extension) and the elbow flip:
   the "rubber" front leg.
4. **Non-uniform build scale.** `variety.BUILDS` applies a non-uniform object scale (width / length / height factors ±3-20 %). The rig's
   world-space constraints (Stretch To, Copy Scale, inherit-scale AVERAGE) then change the hind cannon length by 1-5 % **even at rest**
   (`test_aniso.py`: aniso (1.2, 1, 1) -> hind cannon 1.047; (0.93, 1.0, 1.04) -> 0.971).

### How bad v0.11m was (all frames)
`research/legs_fix/run_audit_v11m.sh` re-planned every v11m series in geometry-only mode with the old code (`NOCTA_LEGFIX=0`) and
measured every frame. The re-run reproduces the dataset exactly (2D key points identical, < 0.5 px) for 32 of 33 series
(seq_202 differs: its accepted try came after a label-pass reject that the geometry-only run skips), so the numbers below are the
real dataset: 1075 frames, `research/legs_fix/stats_v11m.json`.

| measure (leg deform bones vs rest length) | v0.11m |
|---|---|
| frames with any leg bone > 1 % off its length | **1061 / 1075 (98.7 %)** |
| > 5 % | 742 (69 %) |
| > 10 % | 558 (52 %) |
| median of the per-frame worst bone | 10.7 % |
| 90th percentile / max | 59.6 % / 151.9 % |
| frames with a joint outside the anatomical limits | 881 |
| worst bone when stretched | humerus (upper arm) 764 frames, hind cannon 258, tibia 27, femur 12 |
| every activity affected | walk 122/122, turn_haunch 385/389, paw 106/106, ... |

The four screenshot frames (`research/legs_fix/screenshot_frames_v11m.txt`):

| frame | what was measured |
|---|---|
| seq_208_f004 | left humerus ×1.68, left forearm ×1.44, right carpus bent back 24°, hocks opened 25-27° |
| seq_209_f026 | left humerus ×1.63, left forearm ×1.41, hocks opened 30-32° |
| seq_212_f010 | left femur / tibia ×1.03, left hind cannon ×1.02, stifle and hock hyper-extended |
| seq_212_f030 | left femur ×1.19, tibia ×1.19, hind cannon ×1.21 (the "much longer hind leg") |

## 3. Fix (`NOCTA_LEGFIX=1`, default; `=0` reproduces v0.11m)
- `nocta_synth.load_rig_horse`: `IK_Stretch = 0` on the four limb parents (also re-set in `apply_pose` with `_ik`), `ik_stretch = 0`
  on all leg MCH IK bones, and an 8° pre-bend of the fore IK solver bones so the elbow always flexes the anatomical way.
- `nocta_synth.build_horse_rig`: the build anisotropy is replaced by a uniform scale with the same volume (geometric mean of the
  three factors). Builds still differ by overall size (pony 0.78-0.88 … draught 1.06-1.16 × the mean factor), but no longer in
  width / length / height ratios. Recorded in the look as `aniso_applied` / `scale_aniso_mean`.
- `motion.plan` (pure Python): a **reach envelope** per leg around its home (fore: 0.20 forward / 0.30 back, hind: 0.38 forward / 0.10
  back, 0.08 in / 0.14 out; scaled with the horse). A planted hoof that passes 72 % of its envelope steps (with ≥ 2 hooves staying down);
  the body may not move a planted hoof past 96 % (it slows / waits for the stepping hoof: a **brake**); landing targets are pulled inside
  80 % and centred on the stance sweep; walk stride is limited so that stride × duty fits the shortest envelope (now 0.53-0.75 m for
  the reference horse instead of 0.9-1.45 m); paw and point reach is limited to the envelope.
- `motion._legfix` (Blender side, every frame):
  1. scapula retraction: a fore hoof behind the shoulder rotates the scapula back (≤ 14°), like a real walk;
  2. trunk: withers and croup drop just enough (≤ 4.5 cm, separately via trunk pitch) that every weight-bearing leg reaches its hoof
     (inverted-pendulum vertical motion of the trunk);
  3. fore column: on a planted fore leg the cannon is turned about the coffin joint (hoof stays flat) to the fetlock → point-of-shoulder
     line, so the carpus is straight; in swing it is only corrected when the carpus would hyper-extend.
- `src/legqa.py` + `gen_motion.py`: **hard leg QA on every frame of the geometry pass** (`NOCTA_LEGQA=enforce`, default):
  - every leg deform bone (scapula, humerus, forearm, cannon, pastern, hoof; femur, tibia, cannon, pastern, hoof) within 1.0 ± 0.01 of
    its rest length (armature space, so the horse's size does not count);
  - joint flexion vs rest inside `legqa.LIMITS` (deg, + = distal segment swings back): elbow −95…+12, carpus −5…+110, fore fetlock
    −35…+110, stifle −15…+80, hock −85…+15, hind fetlock −35…+110 (the tight side is the impossible direction: hyper-extension);
  - hoof centres ≥ 9 cm apart, left / right cannon + pastern axes ≥ 5.5 cm apart (no leg passing through another).
  Any broken rule rejects the motion try (re-planned, counted as `leg_stretch` / `leg_angle` / `leg_hoof_gap` / `leg_cannon_gap`).
  The numbers go into every frame's meta (`legqa`: max stretch, worst bone, angles, gaps, broken rules) and every clip json.

## 4. Visual check (before the long render)
Close-up leg sheets (`scripts/tools/leg_sheet.py`: every frame cropped around the legs, thin skeleton lines shoulder-carpus-hoof and
stifle-hock-hoof): `research/legs_fix/before_v11m_seq_{208,209,212}_legs.jpg` (old) and
`research/legs_fix/after_pilot_seq_{208,209}_legs.jpg` (pilot, same plans). Before: humerus / forearm visibly elongated, hind leg
stretched straight and long at the end of stance (seq_212 f027-f032). After: fore legs are straight columns in stance with the carpus
flexing only in swing, the hind cannon stays near vertical in stance, the hock always angled, no segment changes length (stretch 0.0 %
on all pilot frames). Lateral 4-beat order is unchanged (LH, LF, RH, RF).

What still is not like a real horse: steps are shorter (box walk, 0.5-0.75 m stride) because the rig has no fetlock extension and the
fore leg is already straight at rest; the trunk drop makes the other fore leg flex its elbow 10-25° at the extremes of stance.

## 5. Dataset v0.11m2
`datasets/noctalo22_v11m2`: 33 series, 1112 frames, split by whole series exactly as v0.11m (train 29 series / 963 frames,
val_iid 4 series / 149 frames; same plan entries: stall template, light, coat, camera ring slot, length). Rendered with
`scripts/run_overnight_v11m2.sh` at commit b33f4d5 (00:37-01:44 MSK, 2 workers). Leg close-up sheets of every series:
`datasets/noctalo22_v11m2/sheets_legs/seq_*_legs.jpg`; before / after of the three reviewed series in `research/legs_fix/`.

**Same plans, not the same motion.** The scene and motion random streams are the same as v0.11m, but a motion try that breaks the
new leg QA is re-planned, so the accepted motion script differs in most series, and in series where a whole scene try was rejected
(e.g. seq_201, tries 3) the scene random details (camera jitter, markings, rug) differ too. The frame count per series is identical.

### Leg QA before / after (every frame)
| measure | v0.11m (1075 frames, 32 series reproduced exactly) | v0.11m2 (1112 frames, 33 series) |
|---|---|---|
| frames with a leg bone > 1 % off its rest length | 1061 (98.7 %) | **0 (0 %)** |
| frames > 5 % / > 10 % | 742 / 558 | 0 / 0 |
| worst bone per frame: median / p90 / max | 10.7 % / 59.6 % / 152 % | 0.00 % / 0.01 % / 0.91 % |
| frames with a joint outside legqa.LIMITS | 881 | 0 |
| frames with hooves / cannons inside each other | 3 / 5 | 0 / 0 |

v0.11m2 joint ranges over all frames (left side; right is similar): elbow.L -86…-0, carpus.L -1…43, f_fetlock.L -1…7, stifle.L -15…48, hock.L -46…10, h_fetlock.L -5…58.
Carpus never hyper-extends (≥ −0.9°), the hock never opens more than 10° past standing.

Render statistics: 43 scene tries and 296 motion tries for 33 series (v0.11m: 35 / 114). Rejected motion tries: leg_stretch 145,
leg_angle 64, wall 47, hoof_still 19, mean_disp 8, hoof_gap 4, cannon_gap 3, unprojectable 3, posecheck 2, plan_leaves_stall 1.
Old checks (slip ≤ 1 cm, sole ±1.5 cm, posecheck, motion thresholds) all still pass on every frame.

Activity mix (frames) v0.11m → v0.11m2: turn_haunch 410 → 229, walk 122 → 206, sniff_walk 100 → 176, paw 106 → 150, onspot 109 → 140,
shift 77 → 79, turn_fore 61 → 60, back 72 → 43, point 55 → 29. Behaviour: moving 538, feeding 176, unstable 398 (v0.11m 665 / 100 / 347).
Support: 2 legs 650, 3 legs 404, 4 legs 52, 1 leg 6 (v0.11m 474 / 608 / 28 / 2). The shorter strides make turns on the haunches less
necessary in small boxes, so the mix moved towards straight walking, which v0.11m's report asked for. Night frames 274 (same).

## 6. Training and evaluation
`scripts/train_v11m2.py`: exactly the v0.11m recipe (yolo26s-pose, warm start from `runs/pose_v1/train/weights/best.pt`, 54 epochs,
batch 16, imgsz 640, close_mosaic 10, MPS), only the dataset path changed. 01:44-04:08 MSK, no crash. Eval: `scripts/eval_v11m.py`
(unchanged except `NOCTA_EVAL_D`), outputs `runs/pose_v11m2/eval/METRICS.md` (val = **v0.11m2** val; the table still says
`syn_v11m_val` because the set name is hard-coded) and `runs/pose_v11m2/eval_on_v11m/METRICS.md` (val = old v0.11m val).
Extra check: `research/legs_fix/real_conf_sweep.py` (+ `.json`), real frames at detection thresholds 0.25 / 0.1 / 0.05.

found = best box IoU ≥ 0.3 at conf 0.25; PCK over all GT points with v > 0, misses count as misses.

| set (frames) | model | found | PCK@0.05 | PCK@0.1 | PCK@0.2 | front legs @0.1 | hind legs @0.1 | hoof PCK@0.05 | hoof PCK@0.1 | leg spread |
|---|---|---|---|---|---|---|---|---|---|---|
| **real, all (76)** | pose_v1 | 30 | 0.127 | 0.263 | 0.395 | 0.338 | 0.184 | 0.119 | 0.239 | 1.10 |
| | pose_v10s | 49 | 0.155 | 0.311 | 0.524 | 0.354 | 0.299 | 0.124 | 0.279 | 1.61 |
| | pose_v11m | **57** | 0.141 | 0.399 | 0.592 | 0.390 | **0.385** | 0.124 | 0.333 | 1.34 |
| | pose_v11m2 | 46 | **0.240** | **0.465** | **0.647** | **0.585** | 0.361 | **0.284** | **0.423** | **0.85** |
| real, night IR (36) | pose_v11m | 36 | 0.178 | 0.477 | 0.677 | 0.593 | 0.343 | 0.178 | 0.433 | 2.35 |
| | pose_v11m2 | 35 | **0.392** | **0.682** | **0.935** | **0.926** | **0.509** | **0.533** | **0.756** | 1.14 |
| real, day (35) | pose_v11m | **19** | **0.114** | **0.334** | **0.527** | 0.146 | **0.430** | 0.091 | **0.273** | 6.41 |
| | pose_v11m2 | 11 | 0.094 | 0.270 | 0.391 | **0.171** | 0.258 | 0.091 | 0.172 | 1.42 |
| real, wyze (5) | pose_v11m | 2 | 0.000 | 0.175 | 0.300 | 0.000 | 0.250 | 0.000 | 0.083 | n/a |
| | pose_v11m2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | n/a |
| v0.11m2 val (149) | pose_v1 | 149 | 0.894 | 0.997 | 1.000 | 1.000 | 0.998 | 0.878 | 0.997 | 1.02 |
| | pose_v11m | 149 | 0.971 | 1.000 | 1.000 | 1.000 | 0.999 | 0.903 | 0.998 | 1.00 |
| | pose_v11m2 | 149 | **0.986** | 1.000 | 1.000 | 1.000 | 1.000 | **0.953** | 1.000 | 0.98 |
| old v0.11m val (149) | pose_v11m | 147 | **0.746** | **0.915** | **0.976** | 0.753 | **0.928** | **0.572** | **0.819** | 0.91 |
| | pose_v11m2 | 144 | 0.655 | 0.851 | 0.951 | **0.755** | 0.838 | 0.502 | 0.755 | 0.88 |
| v0.10s val (142) | pose_v11m | 128 | 0.777 | 0.882 | 0.901 | 0.845 | 0.869 | 0.592 | 0.843 | 1.00 |
| | pose_v11m2 | **142** | **0.860** | **0.982** | **1.000** | **0.942** | **0.973** | **0.695** | **0.940** | 0.98 |
| v0.10 test100 std (82) | pose_v11m | 75 | **0.653** | **0.836** | **0.899** | **0.783** | **0.834** | 0.460 | **0.765** | 0.91 |
| | pose_v11m2 | 75 | 0.614 | 0.801 | 0.874 | 0.761 | 0.793 | **0.478** | 0.750 | 0.90 |

Real per-hoof PCK@0.1 (l_front / r_front / l_hind / r_hind): v11m 0.449 / 0.226 / 0.311 / 0.222, v11m2 0.580 / 0.548 / 0.378 / 0.000.
Ultralytics box mAP50 on real: v11m 0.900, v11m2 0.903 (pose mAP on real is ~0 for every model: the real labels use few points, so
OKS mAP is not meaningful there). Pose mAP50-95 on the v0.11m2 val: v11m 0.825, v11m2 0.875.
Temporal jitter on the 4 val series (px between neighbouring frames, lower is better): v11m2 is the smoothest on all four
(2.74 / 2.31 / 2.76 / 2.04 vs v11m 2.77 / 2.52 / 2.92 / 2.14).

**Real day frames, looked at.** The real set is one stall camera (`stable1`: 35 day frames with a horse, 36 night) plus 5 Wyze frames.
In the day clip the horse stands in the far corner, cut by the top edge of the image. v11m2 finds no box at all (even at conf 0.05) on
21 of these 35 frames, v11m on 3; where v11m2 does fire, its box is tighter (median IoU 0.91 vs 0.76) and more confident (0.80 vs
0.33). At conf 0.05: day found v11m 28 vs v11m2 14; night 36 vs 36 (night PCK@0.2 0.677 vs 0.960).

## 7. Conclusion
1. **Cause found and fixed at the source.** The stretching came from Rigify IK stretch being on (`IK_Stretch = 1`, `ik_stretch = 0.1`),
   a foot planner that let planted hooves fall out of reach, a fore cannon that was not aligned with the leg, and non-uniform build
   scaling that stretched the hind cannon by 1-5 % even at rest. In v0.11m, 98.7 % of frames had a leg bone more than 1 % off its
   length (median worst bone +10.7 %, max +152 %); in v0.11m2 it is 0 of 1112 frames (max 0.9 %), with every joint inside anatomical
   limits and no hooves or cannons passing through each other. This is now enforced per frame (`src/legqa.py`), logged in the meta,
   and a frame that breaks it is never written.
2. **Visual check.** I looked at the leg close-up sheets of the pilot and of the final series (incl. the same series ids Lex flagged):
   legs keep their length, fore legs are straight columns in stance, hind cannons near vertical, strides 0.5-0.75 m. Remaining
   weaknesses I can see: the walk is still a planner-driven 4-beat walk, not captured motion (stance looks a bit stiff); PFERD mocap
   is now on disk to replace it.
3. **Model.** pose_v11m2 is clearly better on real night IR frames (PCK@0.05 0.178 → 0.392, hoof PCK@0.05 0.178 → 0.533,
   PCK@0.2 0.677 → 0.935) and on all-real keypoint accuracy (PCK@0.05 0.141 → 0.240) even though it finds fewer horses, and its leg
   spread on real is closer to the truth (0.85 vs 1.34: v11m's real leg predictions were scattered). It is the best model so far on
   its own val, on the v0.10s val and in temporal jitter.
4. **Where it got worse (honest).** (a) Real day clip: v11m2 misses the horse on 21/35 frames where it is cut by the top image edge
   (v11m: 3), so all-real "found" drops 57 → 46 and day PCK drops. (b) On the old v0.11m val it scores lower (0.746 → 0.655 PCK@0.05):
   expected, because those labels contain the stretched legs. (c) On the v0.10 test100 standing set it is slightly lower (0.653 →
   0.614 PCK@0.05). The real test set is two clips from one camera: differences of a few frames are not statistically solid.
5. **Likely reason for the day-clip miss (hypothesis, not tested):** v0.11m2's motion differs from v0.11m (shorter strides, fewer
   turns on the haunches), so the horse ends up near the frame edge less often; the plan's partial-visibility share is the same,
   but the accepted motions are not. Next step: add / up-weight frame-edge crops (crops.py `frame_edge`) in the next series render, and
   evaluate with box conf 0.1 as well. Do not tune on these 76 frames; annotate a larger real set first (workstream D).

Decisions (proposed):
- Decision: leg bones are rigid; `NOCTA_LEGFIX=1` and the per-frame leg QA (`NOCTA_LEGQA=enforce`) are the default for every new render.
- Decision: builds are scaled uniformly (volume-preserving); non-uniform aniso scale is off because it stretches world-space limb constraints.
- Decision: v0.11m (stretched legs) is retired as training data; keep it only as a negative example / ablation.
- Decision: pose_v11m2 replaces pose_v11m as the current synthetic baseline, with the day frame-edge miss recorded as an open issue.

## Provenance
Plans: `out/v11m_plans/full.json` and `out/v11m_plans/chunks/chunk_XX.json` (unchanged from v0.11m), seeds 3000 + chunk number, copied
into `datasets/noctalo22_v11m2/provenance/`. Generator commit: see `datasets/noctalo22_v11m2/provenance/chunk_*_env_*.json`.
Pipeline: `scripts/run_overnight_v11m2.sh` (restartable: finished chunks are skipped, training resumes from last.pt).
