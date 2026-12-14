# pose_v11m: model trained on the v0.11m continuous-motion dataset

## Data
- datasets/noctalo22_v11m: 33 series of 30-40 frames (1112 frames). Generator branch synth/v0.11-motion, commit 13ccb87
  (provenance in the dataset; sheet-loop fix c07e49b does not change frames).
- Motion: new IK-driven planner (src/motion.py, src/gen_motion.py), not the hand-made pose library. Four-beat walk
  (LH, LF, RH, RF; duty 0.60-0.65; stride scaled to the box), turns on forehand/haunches, stepping back, steps on the spot,
  pawing, hind weight shift with toe rest and hip drop, front leg pointed forward, sniffing the floor while walking,
  head/neck noise with events (look aside, look at camera, lower to floor), flank glances, independent ears, tail swish,
  trunk bob/roll. Planted hooves are held by a contact lock (no slide/sink/float).
- Only the stall templates of seq_110 / 114 / 116 (presets 3, 21, 18): 11 series each (370 / 368 / 374 frames).
- Camera ring: 10 azimuth slots (36° ± 8°) per box, height 2.46-3.39 m, aimed at box centre with jitter, same lens / FOV
  as v0.10. One camera per series. The zone mask is now ray-cast per camera through the stall prism, so it no longer cuts
  off box corners or the horse.
- All 21 coats; 23 day/artificial and 10 night series (274 night frames, IR included); 13 series with rugs.
- Split by series: train 29 series (963 frames), val_iid 4 series (149 frames). Val coats (chestnut_light, grey_dapple,
  roan_black, buckskin) and val camera slots are not used in train (asserted by make_motion_plan.py).
- Slice legs_moving (val frames where some hoof moved > 5 px at 1920 px since the previous frame): 139 of 149
  (datasets/noctalo22_v11m/slice_legs_moving_val.txt).
- Contact sheets: datasets/noctalo22_v11m/sheets/seq_*_01.jpg (frames) and seq_*_motion.jpg (hoof crops, colour = planted /
  toe rest / swing).

### Motion checks (all frames passed; failed tries were regenerated)
| check | threshold | result |
|---|---|---|
| duplicate frames (keypoint hash, image md5) | none | 0 |
| mean 2D displacement of 22 GT kps | ≥ 1.5 px/frame at 1920 px | all frames |
| some hoof moves every 2 frames | ≥ 2 px at 1920 px | all frames |
| planted hoof slip / sink | ≤ 1 cm / ±1.5 cm | all frames |
| posecheck LIMITS | pass | all frames |

Rejected motion tries (regenerated): wall 52, hoof_still 20, slip 19, mean_disp 11, sink 7, plan_leaves_stall 2,
unprojectable 2, label 1, posecheck 1 (114 motion tries over 35 scene tries for 33 series).

Activity mix (frames): turn_haunch 410, walk 122, onspot 109, paw 106, sniff_walk 100, shift 77, back 72, turn_fore 61,
point 55. Behaviour labels: moving 665, unstable 347, feeding 100. Support: 3 legs 608, 2 legs 474, 4 legs 28, 1 leg 2.

### Mild degradation
`--mild` (src/cctv_degrade.py MILD, recorded in each meta): noise ×0.5, read noise ×0.5, chroma noise ×0.5, sharpen
×0.5, JPEG quality raised to 97 for half the frames, white-balance error ×0.5, raised blacks ×0.5.
Measured on colour frames: noise sigma 3.0-4.6 against 9.15 in v0.10s, Laplacian variance 1168-2574 against 5193
(about ½-⅓ of the noise and much less sharpening halo). On the one IR chunk measured the noise was higher than v0.10s
(2.35 against 1.54); the sample is small, but IR noise was not reduced.

## Decisions taken without asking
- Rendered at 640 px like v0.10s (1920 px render would not fit one night); all motion thresholds are applied in
  1920-px units so they mean what the prompt asked.
- Two Blender workers in parallel, 3 series per chunk; about 17 frames/min overall (render 1 h).
- Small boxes make the planner turn a lot, so turns dominate the activity mix (turn_haunch 37 %). I kept it rather than
  forcing walks into walls.
- gen.py:63 (`--plan` ignoring clips): already fixed in v0.9 (pick_pose uses the plan clip entries); the motion path does
  not use it. No change.
- Jaw motion kept very small after the tongue became visible in the pilot.

## Training
- yolo26s-pose, warm start from runs/pose_v1 best.pt, 640 px, batch 16, MPS, same augmentations and flip_idx as v10s,
  54 epochs with the last 10 without mosaic (epoch count, no time limit). 03:39 → 05:57, about 2.6 min/epoch.
- Final synthetic val: pose mAP50 0.913, mAP50-95 0.444. On its own train split: PCK@0.1 0.957, pose mAP50 0.995, so
  there is a train/val gap (some overfitting to 29 series).
- Weights: runs/pose_v11m/train/weights/best.pt, last.pt, epoch0..50.pt.

## Metrics (full table: METRICS.md; raw numbers: eval/eval.json)
| set | model | found | PCK@0.05 | PCK@0.1 | PCK@0.2 | hoof PCK@0.1 |
|---|---|---|---|---|---|---|
| v11m val (149) | pose_v1 | 147 | 0.673 | 0.908 | 0.972 | 0.817 |
| v11m val (149) | pose_v10s | 143 | 0.640 | 0.864 | 0.943 | 0.789 |
| v11m val (149) | pose_v11m | 147 | 0.746 | 0.915 | 0.976 | 0.819 |
| v11m val, mean-pose baseline | - | - | - | ~0.10-0.11 | - | 0.11-0.12 |
| legs_moving (139) | v1 / v10s / v11m | - | 0.666 / 0.637 / 0.749 | 0.903 / 0.860 / 0.911 | 0.970 / 0.940 / 0.974 | - |
| v10s val (142) | pose_v10s | 142 | - | - | 1.000 | - |
| v10s val (142) | pose_v11m | 128 | - | - | 0.901 | - |
| test100 standing (82) | v1 / v10s / v11m | 73 / 72 / 75 | - | 0.816 / 0.771 / 0.836 | - | - |
| real CCTV, all 76 | pose_v1 | 30 | - | 0.263 | 0.395 | - |
| real CCTV, all 76 | pose_v10s | 49 | 0.155 | 0.311 | 0.524 | 0.279 |
| real CCTV, all 76 | pose_v11m | 57 | 0.141 | 0.399 | 0.592 | 0.333 |
| real day (35) | v10s / v11m | 12 / 19 | - | - | 0.394 / 0.527 | - |
| real night (36) | v10s / v11m | 36 / 36 | 0.272 / 0.178 | 0.443 / 0.477 | - | - |
| real Wyze (5) | v11m | 2 | - | - | - | - |

Real box mAP50: v11m 0.900, v10s 0.932. Real pose mAP stays near 0 for all models (see v10s report for why).
Jitter on the val series is lower for v11m than v10s on 3 of 4 series (for example seq_210 5.73 px against 9.85 px).
Prediction overlays: runs/pose_v11m/eval/<model>/pred_sheet_seq_210.jpg and pred_sheet_seq_221.jpg.

## What it means
- On real CCTV the new model is the best so far: it finds more horses (57 of 76 against 49 and 30) and places points
  better at the usual tolerances (PCK@0.1 0.40 against 0.31; PCK@0.2 0.59 against 0.52). The gain is mostly in daylight
  (found 19 of 35 against 12). Hoof PCK@0.1 on real frames rose from 0.28 to 0.33.
- At the tight tolerance it is not better: real PCK@0.05 is 0.141 against 0.155, and on night frames 0.178 against 0.272.
  Night real frames are mostly lying horses and this dataset still has no lying, so the extra night localisation precision
  of v10s is not reproduced.
- On the moving-legs synthetic slice v11m is best (PCK@0.05 0.749 against 0.637 for v10s), but pose_v1 is close at PCK@0.1
  and PCK@0.2. The task "legs collapse on walking horses" is only partly supported: v10s does not collapse legs in the
  box-normalised spread sense (leg spread ratio 0.94 for all models); it is just less precise on the hooves. All models are
  far above the mean-pose baseline, so the val is not trivially solved by a fixed pose.
- Walking is the weakest activity (v11m PCK@0.1 0.787, front legs 0.515). Front legs in swing are the hardest points.
- v11m is worse than v10s on the v10s val (found 128 of 142, PCK@0.2 0.90 against 1.00): training on only 3 stall templates
  narrowed the scene distribution. Box mAP50 on real frames also dropped slightly (0.93 → 0.90).
- The real set is small (76 horses, 5 Wyze); differences of a few frames are noise. No seeds or variance across runs yet.

## Next
1. Add lying series (sternal, lateral, getting up) in IR; this is the main gap for real night frames and PCK@0.05.
2. Mix v0.10s (all 26 stalls) and v0.11m (motion) in one training set to keep scene diversity and the motion gains.
3. Rebalance activities: more straight walk and sniff_walk, fewer haunch turns (bigger boxes or explicit walk quotas).
4. Check the IR mild noise path (noise was not halved) and measure it on more frames.
5. Run 2-3 seeds per model and report variance before drawing conclusions from differences under ~0.03.
