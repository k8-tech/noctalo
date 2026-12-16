# 14. Keypoint-set ablation (K3): plan

Date: 2026-12-16. Requested by Lex: "train and validate all the variants" from the open decisions in 10 and 12:
keypoint sets S15 / S22 / S29 / S37, the Horse-30 left/right fix, the 90 APTv2 "horse" boxes in non-horse videos.
Builds on: `10_keypoint_schema.md` (sets, sigmas), `k1/schema_candidates.json` (ordered names, flip pairs),
`12_dataset_conversion.md` + `d1/convert_external/` (converters), `09_agent_plan.md` §3 K3 / §6 E1.

## 1. Question

Does predicting more points hurt the points we already have, and do the extra points (pelvis, fetlocks, elbows,
neck base) carry behaviour signal that S22 lacks? Secondary: how much the Horse-30 L/R fix and the APTv2 box
clean-up matter.

## 2. Variants

All variants: same model, same recipe, same synthetic base, same external real data unless the variant changes it.

| ID | Points predicted | Training data | Purpose |
|---|---|---|---|
| A | S22 | v11m2 synthetic only | baseline = pose_v11m2 (already trained, reuse) |
| B | S22 | v11m2 + external real (schema mask) | effect of real external data |
| C | S15 | v11m2 + external real | annotation set: is a small set enough? |
| D | S29 | v11m2 + external real | proposed training set |
| E | S37 | v11m2 + external real | full master set |
| F | S22 | as B, but Horse-30 with the OLD map (near = left) | size of the L/R error |
| G | S22 | as B, but APTv2 keeps the 90 non-horse-video boxes | size of the box noise |

F and G are cheap one-off sanity runs. Expected [ENGINEERING ESTIMATE]: F clearly worse on L/R points,
G within seed noise (90 of 3,518 APTv2 instances, 2.6 %). If G is within noise, the default is to drop the 90 boxes:
they are labelled horse but sit in wolf/cheetah/deer videos.

Defaults used in B–E until the ablation says otherwise: Horse-30 near side = right; the 90 APTv2 boxes dropped.

## 3. Data preparation (before any training)

1. **Synthetic labels for S29/S37.** v11m2 truth has 22 points. Re-pose every v11m2 frame from its saved plan
   (same seeds, no render: `--dry`-style re-pose) and project the extra landmarks defined in 10 §10 with the
   same camera code; visibility by the same ray rule. Check: re-projected S22 points equal the stored labels
   (max diff < 0.5 px), otherwise stop. Write `labels_S15/ S22/ S29/ S37/` side by side; images are shared.
2. **External real.** Copy `d1/convert_external/` into the repo (`scripts/convert_external/`), run on
   `data/external/` (all downloaded on the Mac): APTv2, AP-10K, Animal-Pose (+VOC2012 images), Horse-30
   (near = right), AwA-Pose (only after its head-point overlay check), Mu2020 kept out of "real" (it is synthetic).
   Extra columns for S29/S37 where a source has them: APTv2/AP-10K `neck`→neck_base, `shoulder`→elbow;
   Animal-Pose front elbow; Horse-30 Elbow, Hip→tuber coxae, fetlocks, Ischium (near side only).
3. **Schema mask.** Every external label carries per-point `schema_mask`. Patch the YOLO-pose loss so that points
   with schema_mask = 0 get no coordinate loss AND no visibility loss (stock ultralytics trains them towards
   "invisible"). Unit test: a batch with masked ears gives zero gradient on the ear visibility channels.
4. **Mixing.** Each epoch: all v11m2 train frames + a fixed-size random draw of external real so that the batch is
   about 50/50 synthetic/real (05 §3.1). Same draw seed across variants.
5. **Splits.** External real: by video/horse (APTv2 video ids, Horse-30 horse ids). Synthetic: by series (as v11m2).

## 4. Training

- Model: yolo26s-pose, 640 px, same initialisation as pose_v11m2 (heads 0–21 copied where the set contains them, new points random), head sized to the set;
  same epochs and schedule as pose_v11m2 (54 epochs, last 10 without mosaic). A second model family (top-down
  RTMPose-m from AP-10K) only when an NVIDIA machine is available.
- Seeds: 1 seed for every variant first; then 3 seeds for the two best + A/B if the differences are close to noise.
- Compute: Mac M4 (MPS). Measured: pose_v11m2 ≈ 2.3 h on 963 train frames. With a 50/50 mix the epoch roughly
  doubles, so ≈ 4–5 h per run [ENGINEERING ESTIMATE]: B–E ≈ 16–20 h (2 nights), F+G ≈ 8–10 h (1 night).
  An NVIDIA GPU would make 3 seeds per variant practical.

## 5. Evaluation

Same harness as REPORT_v11m2 (found, PCK@0.05/0.1/0.2 of the box diagonal, per point, hoof PCK, leg spread), with:

1. **Shared points** (S15 ∩ S22 = 13 points: nose, poll, withers, croup, tail_base, 2 ears, 2 hocks, 4 hooves):
   compared across ALL variants. This is the fair "does more points hurt" test.
2. **Own points** of each set, per point.
3. Test sets:
   - real CCTV 76 frames (S22 labels; AI-made labels, 1 camera mostly: results are indicative, report CIs);
   - held-out external real (APTv2/AP-10K/Horse-30 test videos): the only real GT for neck_base, elbows,
     tuber coxae, fetlocks;
   - synthetic val v11m2 (all S37 points exact) and the 2 demo clips.
   Limitation: no real stall frame has GT for the new points yet. For that, label S15 + S29 extras on ≥ 150 real
   stall frames (10 §11; needs Lex or an annotator).
4. **Behaviour signal** (the reason for S29/S37): on synthetic series with per-frame behaviour labels, feed each
   model's PREDICTED keypoints into a small classifier (2–4 s windows; features: head height, hoof spread,
   pelvic roll from tuber coxae, fetlock angle) split by series; report per-class F1 and unstable F1.
   Also the same with ground-truth keypoints (upper bound).
5. Report: `REPORT_k3_keypoints.md`: table variant × (found, shared-point PCK, own-point PCK, hoof PCK,
   behaviour F1), F and G deltas, decision proposals.

## 6. Acceptance

- Re-projection check passes (S22 from re-pose == stored labels).
- Loss mask unit test passes.
- Every row records data version, map version, seed, commit.
- Conclusions only where the difference exceeds seed noise (or is marked "within noise").

## 7. Order of work

1. (Mac, after the demo v2 clips) Steps 3.1–3.5 + smoke test, about 2–3 h.
2. Night 1: B, C. Night 2: D, E. Night 3: F, G (+ extra seeds if needed). Variant A reuses pose_v11m2.
3. Report after each night with partial tables.
