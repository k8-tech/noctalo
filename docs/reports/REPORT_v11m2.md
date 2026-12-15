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
RESULTS_DATASET

## 6. Training and evaluation
RESULTS_TRAIN

## 7. Conclusion
RESULTS_CONCLUSION

## Provenance
Plans: `out/v11m_plans/full.json` and `out/v11m_plans/chunks/chunk_XX.json` (unchanged from v0.11m), seeds 3000 + chunk number, copied
into `datasets/noctalo22_v11m2/provenance/`. Generator commit: see `datasets/noctalo22_v11m2/provenance/chunk_*_env_*.json`.
Pipeline: `scripts/run_overnight_v11m2.sh` (restartable: finished chunks are skipped, training resumes from last.pt).
