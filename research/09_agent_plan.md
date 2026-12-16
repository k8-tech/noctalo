# 09. Agent plan: keypoint schema, external datasets, optimal synthetic dataset

Date: 2026-12-13. Author: Claude (planning thread), for Lex.
Purpose: copy-paste briefs for Claude agents that work on three workstreams:

- **K. Keypoints** — choose the optimal set of horse keypoints (from datasets, anatomy and behaviour needs).
- **D. Datasets** — pick external datasets, convert them to the NOCTALO format (YOLO-pose + truth JSON), validate the result.
- **G. Generation** — generate the optimal dataset, including an honest decision on Blender vs a game engine.

Plus **E**, the evaluation agent that closes the loop for all three.

Each brief has: goal, inputs (exact paths), steps, outputs, acceptance criteria, where it runs, dependencies.
Section 0 is a shared preamble: paste it at the top of every brief.

---

## Contents

1. [0. Shared preamble (paste into every brief)](#0-shared-preamble-paste-into-every-brief)
2. [1. Overview: agents, waves, dependencies](#1-overview-agents-waves-dependencies)
3. [2. Starting positions (what we already know)](#2-starting-positions-what-we-already-know)
4. [3. Workstream K: keypoints](#3-workstream-k-keypoints)
5. [4. Workstream D: external datasets](#4-workstream-d-external-datasets)
6. [5. Workstream G: generation](#5-workstream-g-generation)
7. [6. Workstream E: evaluation](#6-workstream-e-evaluation)
8. [7. Decisions Lex has to make](#7-decisions-lex-has-to-make)
9. [8. Risks and how the plan handles them](#8-risks-and-how-the-plan-handles-them)
10. [9. Sources checked for this plan](#9-sources-checked-for-this-plan)

---

## 0. Shared preamble (paste into every brief)

```text
You are a research engineer on NOCTALO-22, a Master of IT project (Monash) on computer vision for horses in
individual stalls seen by ordinary stable CCTV cameras. Downstream goal: behaviour time budgets
(feeding/foraging, resting, lying, moving, unstable) for welfare and pain monitoring.

Context you must read first (do not redo this work, build on it):
- /mnt/project-files/research/00_SUMMARY.md        (entry point of the Dec 2026 research pass)
- /mnt/project-files/research/08_horse_stall_team_vs_noctalo.md (latest review; camera ME06, 8-pt stall scheme)
- /mnt/project-files/research/09_agent_plan.md      (this plan; your brief is one section of it)
- /mnt/project-files/noctalo-22-labelling-spec.md   (22-pt schema, visibility rules)
- /mnt/project-files/GENERATION.md, CHANGELOG.md, METRICS.md, REPORT.md
Read further reports (01-07) only where your brief points to them.

Rules
- Language: reports and code in English. Final chat message to the user in Russian.
- Never invent numbers, citations, URLs or licences. Every external claim gets a link you opened today.
  If you could not verify something, write "not verified".
- Mark engineering guesses as [ENGINEERING ESTIMATE].
- Licences: university non-commercial research. NC / academic-only is acceptable; still cite every dataset
  and model, record its licence, and respect "no redistribution" (PFERD, VAREN).
- /mnt/project-files is a network mount and is nearly full (~0.7 GB free of 10 GB). Write only small files
  there (reports, scripts, labels, json, preview jpgs < 2 MB). Never write images datasets there. Put new
  files in your own subfolder, use a trailing slash on dir paths, never search the whole folder, re-read a
  file ~10 s after writing it.
- Lex's Mac (repo: /Users/stellaraleks/Desktop/dev/noctalo/noctalo-synth-prototype-v0.3) may be busy with
  another agent's overnight render/training run (dataset v11m, model pose_v11m, branch synth/v0.11-motion).
  Do not start renders or training on the Mac, do not switch branches, do not touch out/, runs/,
  datasets/noctalo22_v11m unless your brief says the Mac is free. Read-only access is fine.
- Never split real data by random frames: split by horse and by camera/video.
- Record provenance: generator commit, plan/config, seeds, package versions, for every dataset or model.
- Finish with: report path, 10-20 line summary, what is not verified, what needs Lex's decision
  (each as a one-line "Decision needed:").
```

**Code access (read before launching any cloud agent).** The repository lives only on the Mac
(the GitHub repo thread is still waiting on Lex). Cloud agents need the code. Options, best first:

1. Lex pushes the repo to a private GitHub repo and attaches it to the project; cloud agents clone it.
2. Fallback: one agent snapshots `src/ scripts/ configs/ docs/ assets/horse-rigged.blend` (no `out/`, `runs/`,
   `datasets/`) from the Mac folder into `/mnt/project-files/code_snapshots/noctalo_<commit>.tar.gz`
   (expected tens of MB; check size first) and the cloud agents unpack it in their container. Snapshots are
   read-only copies: changes come back as a patch file (`git format-patch` style) that Lex applies on the Mac.

---

## 1. Overview: agents, waves, dependencies

| ID | Agent | Runs on | Needs | Wave |
|---|---|---|---|---|
| K1 | Keypoint schema study (literature + anatomy + behaviour + resolution) | cloud | — | 1 |
| K2 | Keypoint detectability and behaviour-signal measurement on synthetic truth | cloud (bpy/numpy, CPU) | code snapshot, K1 draft | 2 |
| K3 | Keypoint schema ablation (train 9/13/17/22/+extras) | NVIDIA (or Mac when free) | D3, G4 dataset, K1 | 4 |
| D1 | Converter library external → NOCTALO (labels only) | cloud | keypoint_maps.json | 1 |
| D2 | Conversion validator + QA sheets | cloud | D1 | 2 |
| D3 | Build `ext_real_v1` with images on the Mac | Mac (when free) | D1, D2 | 3 |
| G1 | Engine decision: Blender vs UE / Unity / Isaac Sim (study + benchmark plan) | cloud (+ NVIDIA spike optional) | — | 1 |
| G2 | Horse shape variety (VAREN / hSMAL / asset meshes) into the rig | cloud (bpy CPU) | code snapshot | 2 |
| G3 | Real motion (PFERD retarget) + unstable / lying / transition clips + per-frame behaviour labels | cloud (bpy CPU) | code snapshot, K1 | 2 |
| G4 | Optimal dataset spec v12 + plan configs + geometry match to real CCTV | cloud (dry runs) | v11m report, K1, G2/G3 partial | 3 |
| G5 | Render v12 at scale | NVIDIA Linux (Cycles OptiX) or Mac | G4 | 4 |
| E1 | Evaluation harness + real test set freeze + experiments | cloud harness, NVIDIA training | D3, G5 | 3–5 |

Waves (each wave can start when the previous one has delivered its outputs):

```
Wave 1 (now, all cloud, parallel):  K1   D1   G1
Wave 2:                             K2 (after K1 draft)   D2 (after D1)   G2   G3
Wave 3 (Mac free after v11m):       D3   G4   E1-harness
Wave 4 (GPU):                       G5   K3
Wave 5:                             E1 experiments → paper tables
```

Key dependency rules:
- **Rendering must not wait for the schema decision.** G2/G3/G4 make the generator write a *superset* of
  landmarks into `truth/<frame>.json` (all 22 + every candidate from K1). The YOLO txt stays 22 points.
  Any final schema is then a projection of truth JSON, no re-render needed.
- D1 converts to the 22-pt master now. If K1 adds points, external sets only gain columns where the source
  has them (for example Horse-30 `Hip`, fetlocks), so D1 output stays valid.
- E1 freezes the real test set before any K3/G5 experiment uses it.

---

## 2. Starting positions (what we already know)

Short, so agents do not redo it. Full evidence in the files named.

**Keypoints** (`datasets/keypoint_mapping.md`, `keypoint_maps.json`, `research/05` §1.2, `research/07` §3.1, `research/08` §1, §3.6):
- NOCTALO-22 = AP-10K 17 order + l_ear, r_ear, withers, croup, tail_tip. Spec: `noctalo-22-labelling-spec.md` §2.
- Measured: AP-10K `neck` on horses is mid-neck (0.53 along eye→shoulder vs 0.17 for our poll) and AP-10K
  `shoulder` is the elbow. These map to v=0. The spec still calls them "approximate": needs a fix.
- Usable points per source: AP-10K 13, Animal-Pose 17, Horse-30 12 (near side = left), Mu2020 15, PFERD 21 (3D).
  No real image set has croup or tail_tip; poll only in PFERD.
- Other schemes: Martin-Cirera 9 (nose, withers, tail base, 2 ears, 4 hooves), horse-stall-team 8 (nose,
  poll, withers, tail base, 4 hooves), SuperAnimal-Quadruped 39, TigDog 18/19, Horse-30 22 one-sided.
- Real-frame errors are largest on nose and tail_base (~100 px; head/tail swap on lying horses, METRICS.md).
- Real day horse is ~5 % of the frame area (00_SUMMARY §1). On ME06 640×480 that is roughly a 160×100 px
  box, where an eye is about 1–3 px [ENGINEERING ESTIMATE, K2 measures it].

**Datasets** (`datasets/README.md`, `research/03`, `07`, `08` §4): in project folder: horse30, mu2020_synthetic_horse,
pferd, aptv2_annotations, animal_pose, awa_pose_horse (labels only), varenposer_sample. README-only (fetch on
Mac via `datasets/fetch_on_mac.sh`): ap10k_yolo, dlc_horse_gait, haf2024_pain_crops. No public stall video
with keypoints; no public "unstable" class.

**Generator** (`GENERATION.md`, `REPORT.md`, `CHANGELOG.md`): v0.10 CCTV profile (barrel lens polynomial,
calib 0.35 px, relief bedding, IR presets, CCTV output stage), ~5–25 s per accepted frame on the M4.
pose_v10s: real PCK@0.2 0.524, found 49/76. v0.11-motion / v11m is being made tonight by another thread
(report will be `REPORT_v11m.md` in the Mac repo). Known: one mesh, hand-made poses, no per-frame behaviour
labels, no horse mask export, zone mask cuts the horse, camera ME06 profile proposed (08 §3.1).

**Training-side gotcha that affects D and K** [checked in ultralytics source logic, re-verify on the pinned
version]: in YOLO-pose, a keypoint with v=0 is excluded from the coordinate loss, but the keypoint
*visibility/objectness* head is trained towards "not visible" for it. So "absent from this dataset's schema"
(AP-10K has no ears) teaches the model that ears are invisible. External data therefore needs a separate
schema mask and either a patched loss or MMPose-style per-keypoint weights. D1 must write that mask; E1 must use it.

---

## 3. Workstream K: keypoints

### K1. Keypoint schema study

- **Runs on:** cloud. **Depends on:** nothing. **Feeds:** K2, K3, G3, G4, D1 (extra columns), annotation guide.
- **Output:** `/mnt/project-files/research/10_keypoint_schema.md` + `/mnt/project-files/research/k1/schema_candidates.json`.

```text
<paste section 0>

GOAL
Recommend the keypoint set(s) for this project, with evidence. Answer three separate questions, because they
have different costs:
  (a) MASTER set the generator writes (synthetic labels are free, so this can be large);
  (b) TRAINING set the pose model predicts (limited by external real labels and pixel size on CCTV);
  (c) ANNOTATION set humans label on real stall frames (each point costs annotator time and agreement).

INPUTS
- /mnt/project-files/noctalo-22-labelling-spec.md (current 22 points, visibility rules)
- /mnt/project-files/datasets/keypoint_mapping.md, keypoint_maps.json, _preview/09_keypoint_indices.jpg
- /mnt/project-files/research/05_models_and_training_strategy.md §1.2 (model schemas), 07 §3, 08 §1 and §3.5-3.6
- /mnt/project-files/BE_106082.pdf (Martin-Cirera 2024: 9 points, behaviour classes, "unstable" confusion)
- /mnt/project-files/Mu_Learning_From_Synthetic_Animals_CVPR_2020_paper.pdf
- Schemas to compare: Martin-Cirera 9, horse-stall-team 8, AP-10K 17, Animal-Pose 20, TigDog 18/19, Horse-30 22,
  SuperAnimal-Quadruped 39 (deeplabcut/modelzoo/project_configs/superanimal_quadruped.yaml on GitHub),
  PFERD 132 markers, VAREN keypoints (if documented), Giannone 2026 8, Nowak 2024 behaviour definitions.

STEPS
1. Build a union table of all landmarks across schemas: anatomical definition, which datasets have it,
   real-image label count for horses, synonyms/landmark conflicts (e.g. AP-10K neck vs poll).
2. Behaviour signal analysis. For each Martin-Cirera class and for the stall-team posture fields
   (standing / sternal / lateral / transition; head up/mid/down; events lie-down/get-up/roll), write which
   geometric features separate it and which keypoints those features need. Be explicit for "unstable":
   weight shifting between hind legs, resting a hind leg on the toe, one front leg forward, pointing,
   small steps on the spot, looking at the flank. Hypotheses to test (do not assume them):
     - hind-leg resting shows as hip drop on one side: needs left/right points on the pelvis
       (tuber coxae, Horse-30 "Hip") because croup and tail_base sit on the midline;
     - toe-resting shows as fetlock flexion: needs hind fetlocks (Horse-30 has them);
     - pointing / front leg forward needs both front hooves + withers;
     - head-down standing vs lying from above (stall-team's hardest case) needs nose, poll, withers and
       at least the hooves that are visible.
   Find literature on gait/lameness/pain posture that measures these (pelvic tilt, head nod, weight
   shifting frequency) and cite it.
3. Resolution check (theory). For the target cameras (ME06 640x480; 1080p 2.8 mm; 4MP), estimate pixel size
   of each landmark region (eye, ear tip, fetlock, hoof, tail tip) for a horse at the near and far side of a
   4x4 m box. Hand over exact numbers to K2, who measures them on synthetic truth.
4. Annotation cost and reliability: from literature (Horse-30, AP-10K, Martin-Cirera, SuperAnimal papers)
   collect inter-annotator error per point if reported; propose the OKS sigma derivation protocol for our
   set (COCO method: per-keypoint std of normalised annotator disagreement, from >=50 real frames labelled
   twice). List AP-10K / COCO sigmas we can reuse as priors.
5. Propose 3 candidate sets, for example:
     S9  = Martin-Cirera 9 (comparability with the only boxed-horse behaviour paper),
     S13-14 = stall core: S9 + poll + croup + 2 carpus or 2 hocks (pick with evidence),
     S22 = current master,
     S22+ = S22 + candidate extras (l/r tuber coxae, hind fetlocks, maybe front fetlocks, elbow, neck base).
   For each: which external sets can supervise each point, behaviour features it supports, pixel risk.
6. Write the definitions for any new point in the same style as spec §2 (where to place it, side convention,
   visibility rule), plus the mapping from every external schema (extend keypoint_maps.json logic; do not
   edit the existing file, write k1/schema_candidates.json).

OUTPUT
- 10_keypoint_schema.md: union table, behaviour→feature→keypoint table, pixel-size table, 3 candidate sets,
  recommendation for (a) master, (b) training, (c) annotation sets, OKS sigma protocol, spec edits
  (including "AP-10K neck/shoulder = different landmark").
- k1/schema_candidates.json: {set_name: [ordered names]}, flip pairs, skeleton edges, per-source maps.

ACCEPTANCE
- Every point in every candidate set has: written anatomical definition, source datasets with counts,
  at least one behaviour feature that uses it or an explicit "kept for comparability" reason.
- Every behaviour class has at least one cited feature; "unstable" has at least two.
- Claims about schemas are checked against the actual files/configs (yaml, json), with links.
- One-line "Decision needed:" entries for Lex: master set, training set, annotation set.
```

### K2. Keypoint detectability and behaviour signal on synthetic truth

- **Runs on:** cloud (CPU; numpy; bpy only if a dry-run is needed). **Depends on:** K1 draft (candidate
  sets), code snapshot. Uses existing truth JSONs if Lex/the v11m thread copies a sample (see inputs).
- **Output:** `/mnt/project-files/research/11_keypoint_measurements.md` + `research/k2/` (scripts, json, ≤ 5 figures).

```text
<paste section 0>

GOAL
Measure, not guess: (1) how many pixels each landmark gets on target CCTV geometry, (2) how often it is
visible/occluded, (3) how well each candidate keypoint set separates behaviour classes from keypoint
sequences, using synthetic ground truth where labels are exact.

INPUTS
- Code snapshot of the repo (see section 0 "Code access").
- Truth JSONs: ask Lex (or the coordinator) to copy, read-only, from the Mac a sample of
  truth/*.json + meta_*.json for datasets noctalo22_v10s (series) and, when done, noctalo22_v11m
  into /mnt/project-files/research/k2/truth_sample/ (labels only, expected a few MB).
  If extra candidate landmarks (tuber coxae, fetlocks) are not in truth yet, compute them with a bpy dry run
  (--dry 1) on the rig: add the vertices/bones K1 defines and project them with the same camera code.
- Real labels for the 76 real frames (size only): from the Mac, labels only.

STEPS
1. Pixel size: for each landmark, distribution of the distance to its nearest skeleton neighbour and of
   the local body width in px, per camera profile (cctv 1080p, me06 640x480) and per posture. Flag points
   whose median separation is < 4 px at ME06 resolution [threshold: ENGINEERING ESTIMATE, justify].
2. Visibility: share of v=2 / v=1 / v=0 per landmark per posture and per mount (corner, side wall,
   front_wall_high). Use the "annotator visibility" rule from 08 §3.6 if implemented, else the ray rule.
3. Behaviour separability: on synthetic series with per-frame labels (v11m has motion; if per-frame behaviour
   labels are missing, derive posture/head labels from truth as in 08 §3.5), compute simple features per
   candidate set (head height ratio, hoof spread, hip asymmetry, hoof displacement over 2-4 s windows),
   train a small classifier (logistic regression / gradient boosting, split by series) per set and report
   balanced accuracy and per-class F1. This is an upper bound with perfect keypoints; repeat with Gaussian
   noise matched to current real errors (METRICS.md: ~30-100 px on 1080p) to see which sets survive noise.
4. Recommend: which candidate points to drop for training (too small / mostly occluded / no behaviour value).

OUTPUT
- 11_keypoint_measurements.md with tables and ≤5 figures; k2/*.py reproducible from the json sample.

ACCEPTANCE
- Numbers per landmark × camera profile × posture; classifier results per set with series-level splits,
  3 seeds, mean ± std.
- Clear statement that synthetic behaviour separability is an upper bound, not a real result.
```

### K3. Keypoint schema ablation (training)

- **Runs on:** NVIDIA (preferred) or Mac when free. **Depends on:** K1 sets, D3 (`ext_real_v1`), G4/G5 data,
  E1 harness and frozen real test set.
- **Output:** `research/14_keypoint_ablation.md`, configs, run logs.

```text
<paste section 0>

GOAL
Decide the training keypoint set with real-test evidence: does predicting more points hurt or help the
points that matter for behaviour?

STEPS
1. Same data, same model (top-down: detector crop → RTMPose-m or ViTPose-B initialised from AP-10K, head sized
   to the set; plus YOLO26-pose single-stage as a second model family), train with sets S9, S13-14, S22, S22+.
   External real data uses the schema mask from D1 (no visibility penalty for schema-absent points).
2. Evaluate on the frozen real test set (E1) only on the SHARED points (S9 ∩ others) and on each set's own
   points: PCK@0.05/0.1/0.2 (bbox diagonal), OKS-AP with the sigma protocol from K1, per slice
   (day/night, standing/lying, camera).
3. Downstream: feed predicted keypoints of each set into the behaviour baseline of E1 (on synthetic series
   and, when available, on labelled real clips); report balanced accuracy and per-class F1.
4. 3 seeds per setting, report mean ± std; note the test set size and its confidence interval.

ACCEPTANCE
- A table: set × (shared-point PCK, own-point PCK, behaviour F1) with CIs; a one-line "Decision:" proposal.
```

---

## 4. Workstream D: external datasets

Target format, same as the generator:
- `images/<split>/<id>.jpg`, `labels/<split>/<id>.txt` (YOLO-pose, 1 class, 22 × (x, y, v), normalised, 71 numbers per line),
- `truth_ext/<id>.json` (our name for external truth; synthetic uses `truth/`): source dataset, source id,
  original keypoints with source names, mapped keypoints, per-point `quality` (exact/approx/check),
  per-point `schema_mask` (1 = the source defines this point, 0 = absent from the source schema),
  licence id, horse/video id when known (for splitting), bbox source.
- `data.yaml` with `kpt_shape: [22, 3]`, `flip_idx`, and a reference to the sigma file.
- `provenance/` with converter commit, keypoint_maps.json hash, source archive sha256.

### D1. Converter library (labels only)

- **Runs on:** cloud. **Depends on:** nothing (uses existing mapping). **Feeds:** D2, D3.
- **Output:** code in `/mnt/project-files/research/d1/convert_external/` (to be copied into repo
  `scripts/convert_external/`), label-only converted sets in `/mnt/project-files/research/d1/out_labels/`
  (txt + json only, no images; check size < 100 MB), and `research/12_dataset_conversion.md`.

```text
<paste section 0>

GOAL
One CLI per source that converts external horse pose annotations to the NOCTALO-22 format above,
driven by /mnt/project-files/datasets/keypoint_maps.json (do not hard-code maps). Plus a COCO-keypoints
exporter (NOCTALO → COCO json) for MMPose / DeepLabCut, as required by the project instructions.

INPUTS (all in /mnt/project-files/datasets/, each folder has a README with licence and sha256)
- animal_pose/keypoints.json (+ Self_collected_Images.tar.gz; VOC images are not downloadable here)
- aptv2_annotations/APTv2_annotations.zip (horse + zebra; keep horse only, keep zebra as optional flag)
- horse30/horse10.tar.xz.part00..01 (cat parts, untar into a scratch dir in your container, not in /mnt)
- mu2020_synthetic_horse/*.zip parts (synthetic; labels + masks)
- awa_pose_horse/annotations_horse/*.pickle (images in AwA2, not downloaded)
- ap10k_yolo/README*.md (data only on the Mac; write the converter against the documented YOLO layout and
  test it on a tiny hand-made fixture)
- varenposer_sample (names undocumented: convert only after resolving names, else skip with reason)
- PFERD: not an image dataset here (mocap). Out of scope for D1; used by G3.
- keypoint_mapping.md for the evidence behind each map entry.

STEPS
1. Package layout: convert_external/{common.py, animal_pose.py, aptv2.py, ap10k_yolo.py, horse30.py,
   mu2020.py, awa_pose.py, to_coco.py, cli.py}, tests/ with tiny fixtures (3-5 annotations per source,
   hand-checked).
2. Common rules:
   - absent-from-source point → x=y=0, v=0, schema_mask=0; present but unlabeled/occluded in source → follow
     the source's own visibility semantics and document the mapping per source (COCO v1/v2, DLC NaN,
     Horse-30 one-sided);
   - map left/right by the horse's own side; for Horse-30 near side = left (verified in keypoint_mapping.md),
     mark the far side as schema_mask=0, not v=0 visible-missing;
   - bbox: source bbox if present, else from keypoints + margin (record which);
   - never fill a point from a "similar" point (keypoint_mapping.md rule);
   - keep source ids, horse/video ids, and split hints so D3 can split by horse/video;
   - deterministic output order; write a manifest.csv (id, source, split hint, n points with schema_mask=1,
     n visible).
3. Round-trip test: NOCTALO → COCO → NOCTALO is lossless for all fixtures.
4. Run on every source available in the container; write label-only outputs.

OUTPUT
- Code + tests; out_labels/<source>/{labels,truth_ext,manifest.csv}; 12_dataset_conversion.md with per-source
  counts (images, horse instances, points per instance), mapping decisions, things skipped and why.

ACCEPTANCE
- `pytest` green; fixtures cover every source and every special rule (one-sided, chin-as-nose, dropped
  AP-10K neck/shoulder).
- For every source: instance count equals the count in its README (or the difference is explained).
- No image files written to /mnt/project-files.
```

### D2. Conversion validator and QA

- **Runs on:** cloud. **Depends on:** D1 outputs. **Feeds:** D3, E1.
- **Output:** `research/d2/validate_external.py`, QA sheets (≤ 8 jpg, each < 2 MB), section "Validation" appended
  to `12_dataset_conversion.md` (re-read the file first; D1 owns the rest of it).

```text
<paste section 0>

GOAL
Prove the converted labels mean what we think they mean, before anybody trains on them.

STEPS
1. Overlay sheets per source: 24 random instances + 24 worst-scoring instances from step 2, with NOCTALO
   index and name at each point, skeleton from the spec, bbox. Use images available in the container
   (Horse-30, Mu2020, Animal-Pose self-collected); for sources without images here, prepare the script so
   D3 runs it on the Mac.
2. Automatic checks per instance (report distributions per source and against NOCTALO synthetic truth
   from k2/truth_sample if present):
   - bone-length ratios (shoulder→carpus / carpus→hoof, stifle→hock / hock→hoof, eye→nose / eye→poll ...)
     against the NOCTALO distribution: catches landmark-definition shifts like the AP-10K neck/shoulder case;
   - left/right swap test: for side views, left points should be on the same image side as the left eye
     given the head direction; flag instances where swapping L/R improves consistency;
   - keypoints outside bbox, duplicated coordinates, v>0 with (0,0), schema_mask/visibility contradictions;
   - normalised coordinates in [0,1], 71 numbers per line.
3. Cross-source agreement: where two sources label the same images (AP-10K vs APTv2 overlap, if any;
   Animal-Pose vs AwA-Pose class overlap), compare.
4. Write which points per source are "approx" or "check" after validation, and propose updates to
   keypoint_maps.json as a separate file (k-proposals), with evidence. Do not edit the original.

ACCEPTANCE
- Every source has: pass/fail per check with counts, overlay sheet, verdict (use / use with mask / do not use).
- Any landmark whose bone-ratio median differs from NOCTALO by > 25 % is listed with a decision
  [threshold: ENGINEERING ESTIMATE].
```

### D3. Build `ext_real_v1` with images (Mac)

- **Runs on:** Mac, **only after the v11m thread has finished** (check that no Blender/python training
  process is running and REPORT_v11m.md exists). **Depends on:** D1, D2.
- **Output (Mac repo):** `datasets/ext_real_v1/` (images + labels + truth_ext + data.yaml + provenance),
  QA sheets from D2 run on all sources; copy only the report and ≤ 3 sheets to `/mnt/project-files/research/d3/`.

```text
<paste section 0>

GOAL
Assemble the real-image horse pose set we train with, split by horse/video, in NOCTALO format.

STEPS
1. Check the Mac is free (no running gen.py / yolo / blender process; REPORT_v11m.md present). If not, stop.
2. Fetch missing images with datasets/fetch_on_mac.sh (Mac copy: scripts/tools/fetch_external_datasets.sh):
   AP-10K (YOLO layout), and whatever D1 lists as "images missing". Verify sha256 against READMEs.
3. Copy the converter (d1) into scripts/convert_external/ on a new branch `data/ext-real-v1`, run it on all
   sources with images, run the D2 validator, drop instances D2 marks "do not use".
4. Splits: by source video/horse (Horse-30: by horse id, its own split scheme is by horse), AP-10K/APTv2 by
   their own split files; hold out one whole source (Mu2020 is synthetic: keep it as a separate set, not in
   ext_real) for a cross-dataset check.
5. Write data.yaml, flip_idx, sigma file reference, provenance (sha256, converter commit, map hash).
6. Run a 1-epoch smoke training (YOLO26s-pose, CPU or MPS, 20 batches) to prove the files load; do not train
   for real here.

ACCEPTANCE
- Counts per source/split; zero overlap of horse/video ids between splits; smoke run loads every image.
- Report: /mnt/project-files/research/d3/report.md.
```

---

## 5. Workstream G: generation

### Honest position on game engines (starting hypothesis for G1)

My recommendation before G1 runs: **stay in Blender for the 2026–2027 thesis work; move the heavy rendering
to an NVIDIA Linux machine (headless Blender, Cycles OptiX); revisit Unreal only if a measured need appears.**
Reasons, all to be checked by G1:

- The gap is not mainly photorealism. 00_SUMMARY: the real-frame gap came from confidence threshold, camera
  geometry, evaluation noise and pose transfer. v10s improved real PCK@0.2 from 0.395 to 0.524 by fixing
  geometry and motion, with the same renderer. Mu et al. used Unreal and still got 25.3 PCK@0.05 on real
  horses from synthetic only; their gains came from CC-SSL, not the engine.
- The things that limit us are assets and motion: one horse mesh, hand-made poses. These limits stay the same in
  any engine: Unreal would also need horse meshes, grooms and animations, which we do not have.
- Our label pipeline is Blender-specific and validated: polynomial barrel lens rendered natively and labels
  projected with the same polynomial (calib 0.35 px), ray-based visibility (94–96 % agreement with markers),
  26 stalls, relief bedding, fur shader, IR, CCTV stage. Porting means re-validating all of it.
- Speed is not the bottleneck at our scale: 10–30k frames × 5–25 s ≈ 14–210 h on the M4; Cycles OptiX on a
  modern NVIDIA card should be several times faster [ENGINEERING ESTIMATE, G1 measures].
- Current state of the alternatives (checked 2026-12-13): Unreal Engine 5.8 is out (June 2026), and UE6 early access is expected in
  late 2027; **Unity Perception is discontinued** (repository notice says Unity no longer supports it);
  **Isaac Sim** runs on Linux/Windows only, needs an RT-core RTX GPU (minimum RTX 4080, 16 GB VRAM), no
  macOS, so it cannot run on the Mac at all.
- Where an engine would win: long real-time video sequences at 10–25 fps (behaviour model training on
  thousands of clips), physics-based ground contact, and motion matching / Control Rig for locomotion. If
  behaviour training needs > ~100k video frames, rendering cost may matter: that is the trigger to re-open
  the question.

### G1. Engine decision: Blender vs Unreal / Unity / Isaac Sim / Blender-based frameworks

- **Runs on:** cloud (study); optional benchmark spike on NVIDIA. **Depends on:** nothing.
- **Output:** `research/13_engine_decision.md`.

```text
<paste section 0>

GOAL
Give Lex an evidence-based answer to "should NOCTALO move from Blender to a game engine?", with a decision rule
and a cost estimate, not an opinion. Start from the "Honest position" in 09 §5 and try to falsify it.

CANDIDATES
- Blender: Cycles (Metal on Mac, OptiX on NVIDIA), EEVEE (Next), headless bpy on Linux; frameworks built on it:
  BlenderProc, Kubric, Infinigen (incl. Infinigen Indoors; does it have usable quadrupeds?).
- Unreal Engine 5.8 (and UE6 timeline): Movie Render Graph, Path Tracer vs Lumen, lens distortion support,
  Groom hair for mane/tail/coat, Control Rig / motion matching / ML Deformer for horse animation, PCG for
  stall variety, Python scripting, Mac support, licence for research. Existing synthetic-data plugins for UE
  (check what exists and is maintained in 2026; UnrealCV status; Mu 2020 used UE, check their pipeline repo).
- Unity: Perception package is discontinued; anything maintained replacing it? HDRP status.
- NVIDIA Isaac Sim / Omniverse Replicator: requirements (Linux/Windows, RTX >= 4080, 16 GB), animal assets,
  skeletal keypoint annotators, USD pipeline.
- Optional: generative video / diffusion "real-ification" (image-to-image style transfer of renders) as an
  alternative to a new engine; cite evidence for keypoint tasks only.

STEPS
1. Requirements table from our pipeline (read GENERATION.md, CHANGELOG.md, spec): what each engine must do
   to replace Blender: 22+ landmark projection with polynomial barrel lens, per-point visibility rule,
   pixel bbox, amodal + visible horse mask, IR night look, CCTV output stage (can stay Python post-process),
   26 stall templates, relief bedding, coats/markings/fur, rugs, crops, deterministic seeds, provenance.
   For each requirement and engine: native / plugin / custom code / impossible, with links.
2. Cost estimate in person-weeks to reach parity, and what is re-validated (calib, visibility, labels).
3. Speed: collect published or measured s/frame at 1080p for comparable scenes. Write a benchmark protocol
   (same stall, horse, camera, 100 frames) for: Cycles Metal (M4), Cycles OptiX (NVIDIA), EEVEE, UE 5.8 Path
   Tracer, UE Lumen. If an NVIDIA machine and Lex's approval are available, run the Blender part
   (pip bpy, headless) and report; otherwise leave the protocol ready.
4. Domain-gap evidence: find papers that compare engines/renderers for pose or detection sim-to-real
   (e.g. rasterised vs path-traced, BEDLAM's renderer choices, Mu 2020, ZebraPose, PeopleSansPeople).
   Summarise what mattered more: renderer, assets, randomisation, or real fine-tuning.
5. Decision rule: concrete triggers to switch (for example: need > X video frames per week; Blender s/frame >
   Y on NVIDIA; a horse asset pack with grooms + animations only exists for UE). Recommendation for now.

OUTPUT
- 13_engine_decision.md: requirements × engine matrix, cost, speed, evidence, decision rule,
  "Decision:" line, what remains unverified.

ACCEPTANCE
- Every cell of the matrix has a source link or "not verified".
- Includes a fair best case for Unreal, not a strawman.
```

### G2. Horse shape variety

- **Runs on:** cloud (bpy CPU, dry runs + a few low-sample CPU renders); final renders on the Mac/NVIDIA later.
- **Depends on:** code snapshot. **Output:** patch for the repo (`src/shapes/`), `research/g2/report.md`,
  ≤ 4 contact sheets.

```text
<paste section 0>

GOAL
Break the "single mesh" limit: ponies, foals, draft horses, warmbloods, with correct keypoint placement on
every shape, without breaking existing labels.

INPUTS
- research/04_horse_3d_models.md (VAREN, hSMAL, asset packs, licences; top-5 recommendations),
  /mnt/project-files/horse_diversity_guide.md, src/variety.py BUILDS, assets/horse-rigged.blend.
- VAREN / hSMAL need registration: if Lex has not registered, stop at the plan for them and do the
  BUILDS-based route first.

STEPS
1. Pick the route with 04 §4 and current availability: (a) richer BUILDS (non-uniform bone scaling by body
   region, measured breed proportions from literature: withers height, body length, cannon length,
   head length ratios); (b) VAREN/hSMAL PCA shapes transferred to our rig (blend shapes + bone re-fit);
   (c) purchased asset meshes (licence for ML use must be explicit; TurboSquid forbids ML use).
2. Keypoints on new shapes: keypoints are bone/vertex-group based; re-derive joint centres per shape, and run
   calib.py, check_labels.py, check_vis.py on 30 frames per shape class.
3. Proportion QA: compare measured ratios on rendered truth to breed references (cite).
4. posecheck: large horses are rejected more often today; find why and fix or document.

ACCEPTANCE
- >= 5 body types (pony, foal, light, warmblood, draft) render in --dry and in a few CPU renders,
  calib/check_labels/check_vis pass at the existing thresholds, rejection rate per type reported.
- Licences of all assets recorded in the repo (assets/LICENSES.md).
```

### G3. Real motion, behaviour clips, per-frame behaviour labels

- **Runs on:** cloud (bpy CPU, PFERD from `/mnt/project-files/datasets/pferd/`). **Depends on:** code snapshot,
  K1 (extra landmarks to write into truth), coordination with the v11m thread's motion code (read its
  branch `synth/v0.11-motion` and REPORT_v11m.md; do not fork it blindly).
- **Output:** patch (`src/motion/`, clip library), `research/g3/report.md`, preview GIF/MP4s ≤ 5 MB each,
  kept in the Mac repo, not in /mnt.

```text
<paste section 0>

GOAL
Replace hand-made poses with real motion where possible, add the behaviours the project needs most
(unstable/discomfort, lying, transitions, head-down standing), and give every frame its own labels.

STEPS
1. PFERD retarget (08 §3.2): FBX import in bpy → bone map to assets/horse-rigged.blend (one table) →
   segment into 2-10 s clips (standing, head movements, steps, turns) → limit root motion to box size →
   resample to 8 fps (subsample to 4 and 2 fps later). Licence: non-commercial, no redistribution:
   keep PFERD-derived clips out of any public release.
2. Behaviour clips, keyframed or composed from PFERD segments, with variation parameters:
   unstable: weight shift between hind legs (alternating hind-leg rest, hip drop), resting one hind leg
   on the toe, front leg pointing, repeated small steps on the spot, looking at the flank;
   lying: sternal, lateral, with head up/down; transitions: lie-down, get-up, roll (fix hooves sinking/
   leaving the floor: ground contact constraint, report max penetration in cm);
   feeding: head down to floor hay / to feeder / hay net, tied to the actual prop position;
   standing head-down seen from above (stall-team hard case).
3. Per-frame labels in truth JSON and meta (08 §3.5): behaviour (Martin-Cirera 5 classes, overlaps allowed as
   multi-label), moving/non-moving, posture, head up/mid/down (from nose height vs withers), events with
   start/end frames, camera_motion flag (must be static within a clip).
4. Write the K1 candidate extra landmarks (e.g. tuber coxae L/R, fetlocks) into truth JSON (not YOLO txt).
5. QA: foot-skate and floor penetration per clip, joint limits (posecheck), contact sheets, label timelines.

ACCEPTANCE
- >= 30 PFERD-derived clips and >= 15 new behaviour clips (>= 5 unstable variants), each with per-frame labels.
- Hoof penetration <= 2 cm and foot skate <= 3 cm per standing step [ENGINEERING ESTIMATE thresholds].
- Camera static within every clip; clips usable by series mode.
```

### G4. Optimal dataset spec v12 + plans

- **Runs on:** cloud (spec, plan generation, `--dry 1` geometry runs); 100-frame pilot render on Mac when free.
- **Depends on:** REPORT_v11m.md (results of tonight's run), K1 (labels to write), G2/G3 (what is ready;
  do not wait for all of it: version the spec), E1 (real test geometry stats).
- **Output:** `research/15_dataset_v12_spec.md`, `configs/plans_v12/` (in repo patch), geometry report.

```text
<paste section 0>

GOAL
Define the dataset we render next, matched to the real target cameras, and justify every share.

STEPS
1. Target distribution from real data (with E1): horse box area, position in frame, aspect, lens
   distortion, day/night share, posture shares, occlusion, per camera (ME06, Wyze, day overhead, 1080p
   corner). Use the 76 real frames + horse-stall-team frames + any new real video Lex adds.
2. Compose v12: camera profiles (cctv, me06 08 §3.1), IR near-field (08 §3.3), no zone mask in images (08 §3.4),
   neighbour horses unlabeled, horse visible + amodal masks exported, coat strategy from Decisions
   (flattened coat weights + an OOD-texture share labelled as such, Mu-style), body types from G2,
   motion from G3 (stills from clips + series), per-frame behaviour labels.
   Give each factor a share and a reason; keep held-out factors for val_ood like v0.10.
3. Size: two tiers with render-time estimates using measured s/frame: v12-S (~10k stills + ~200 series)
   and v12-L (~30k stills + ~1000 series) [ENGINEERING ESTIMATE sizes; justify with 05 §3.0 and learning
   curve plans in E1]. Each render produces 2-3 post-process variants (degradation, crop) offline from
   NOCTA_KEEP_LIN linear renders.
4. Geometry check with --dry 1 (remember: dry boxes ~1.6x smaller than rendered, GENERATION.md), then a
   100-frame rendered pilot on the Mac when it is free; compare geom_stats.py to the real target; iterate.
5. Write make_plan.py profile `v12` and plan files; fix known bugs if still present (gen.py:63 clips with
   --plan, gen.py:418 natural seed overlap) and record that in CHANGELOG.

ACCEPTANCE
- Rendered pilot matches real target: median horse area and vertical position within ±25 % of real per
  camera profile; night share and lying share within ±5 points of the spec.
- Spec lists every factor, share, reason, and the val_ood held-out factors.
```

### G5. Render v12 at scale

- **Runs on:** NVIDIA Linux (headless Blender with the same version as the Mac, Cycles OptiX) if Lex gives
  access; else the Mac in chunks overnight. **Depends on:** G4 pilot accepted, G1 benchmark (which renderer settings).
- **Output:** `datasets/noctalo22_v12{S,L}/` with provenance; QA sheets; `REPORT_v12.md`.

```text
<paste section 0>

STEPS
1. Pin Blender/bpy version and generator commit; render pilot chunk on the target machine and diff label
   stats against the Mac pilot (same seeds must give the same labels; pixels may differ by device).
2. Render chunks (100 frames each), resumable; nightly QA: check_labels, check_vis on a 2 % sample,
   geom_stats, contact sheets, rejection rate, s/frame.
3. Pack with scripts/pack_v09.py (or its successor), split by series/scene, write provenance.

ACCEPTANCE
- All QA checks pass on the sample; provenance complete; render log with s/frame and failures.
```

---

## 6. Workstream E: evaluation

### E1. Evaluation harness, real test freeze, experiment matrix

- **Runs on:** cloud (harness code, CPU inference on small sets); NVIDIA for training runs.
- **Depends on:** frozen real test (step 1), D3, G5. **Output:** `scripts/eval/` (repo patch),
  `research/16_experiments_v12.md`, results JSON.

```text
<paste section 0>

GOAL
One evaluation harness and one frozen real test set, so K3, D and G results are comparable and honest.

STEPS
1. Real test set: collect the real frames available (76 current, horse-stall-team frames, new CCTV video
   from Lex), fix labels by human review (00_SUMMARY C2: AI labels have OKS 0.57 between passes), fix the zone
   mask problem (C3), split by horse and camera, freeze with a hash. Report size and confidence intervals;
   say clearly that it is too small for fine-grained claims until Lex labels more (target from 05 §3.0:
   >= 150-300 frames, >= 3 cameras, >= 5 horses).
2. Metrics: found rate, PCK@0.05/0.1/0.2 (bbox diagonal), OKS-AP with project sigmas (K1 protocol; until
   measured, use AP-10K sigmas for shared points and larger ones for ears/tail_tip, documented), per point,
   per slice (day/night IR, standing/lying, camera, coat, occlusion). Behaviour: per-class F1, balanced
   accuracy, time-budget error, leave-one-horse-out.
3. Loss mask: implement schema_mask support (YOLO-pose loss patch or MMPose keypoint weights) so external
   data with absent points does not train "invisible" (09 §2 gotcha). Unit test it.
4. Experiment matrix (3 seeds each):
   E-a zero-shot baselines: SuperAnimal-Quadruped, RTMPose/HRNet AP-10K, on shared points;
   E-b synthetic only (v11m, then v12);
   E-c ext_real_v1 only;
   E-d synthetic + ext_real (50/50 batch mix, 05 §3.1);
   E-e E-d + CC-SSL pseudo-labels on unlabeled stall video (Mu 2020);
   ablations on v12 factors: camera degradation clean/degraded/mixed, coat OOD textures on/off,
   crops on/off, motion clips vs static poses;
   learning curve vs number of real labelled frames (0, 50, 100, 300) once real labels exist.
5. Behaviour baseline: Martin-Cirera-style keypoint Transformer (windows 20/60 frames) trained on synthetic
   series with per-frame labels; evaluate on any labelled real clips.

ACCEPTANCE
- Harness reproduces METRICS.md numbers for pose_v1 / pose_v10s within rounding before anything new is
  reported.
- Every result row: data version, model, seed, commit, test hash.
```

---

## 7. Decisions Lex has to make

Each blocks one or more agents; the recommended answer is first.

1. **Code access for cloud agents:** private GitHub repo (recommended) or Mac snapshots. Blocks K2, G2, G3, G4, E1.
2. **NVIDIA machine:** where it is, OS, GPU model, how agents reach it (SSH from the Mac, Remote Control, cloud
   VM). Blocks G5, K3, E1 training, the G1 benchmark. `[fill in]`
3. **VAREN / hSMAL registration** (non-commercial, needs a person to register). Blocks G2 route (b).
4. **Schema decision** after K1+K2: master / training / annotation sets. Blocks K3 and the annotation guide.
   It does not block rendering, because truth JSON carries the superset.
5. **Engine decision** after G1 (recommended now: stay in Blender, render on NVIDIA).
6. **Real data:** which cameras and how many hours of unlabeled stall video can be used for CC-SSL and test;
   ethics/data permissions `[fill in]`.
7. **Project storage:** the project folder is at ~9.3 of 10 GB. The largest items are
   `datasets/mu2020_synthetic_horse` (4.4 GB) and `datasets/pferd` (4.3 GB). Both are needed (D1, G3), but they
   could live on the Mac / external disk once copied there, freeing space for reports and label sets. Lex's call.

---

## 8. Risks and how the plan handles them

| Risk | Where | Handling |
|---|---|---|
| Two agents write to the Mac repo at once (overnight v11m) | D3, G4, G5 | Mac steps wait for REPORT_v11m.md and no running processes; cloud agents deliver patches |
| Schema change forces a re-render | K → G | Truth JSON carries the landmark superset; YOLO txt is a projection |
| External data teaches "invisible" for schema-absent points | D → E | schema_mask in truth_ext, loss patch in E1 |
| Landmark definition mismatch (AP-10K neck/shoulder type) in other sets | D | D2 bone-ratio and L/R checks before training |
| Real test too small / AI-labelled | E | Freeze + human review + CIs; no claims beyond its power |
| Engine move eats the thesis timeline | G1 | Decision rule with triggers; benchmark before any port |
| PFERD / VAREN redistribution | G2, G3 | Keep derived assets out of public releases; record in LICENSES.md |
| Project storage full: refused writes look like they were saved | all | Label-only outputs in /mnt; images stay on the Mac; re-read after writing |

---

## 9. Sources checked for this plan

- Unreal Engine 5.8 release (June 2026) and UE6 timeline: <https://wnhub.io/news/engines/item-51157>,
  <https://www.unrealengine.com/news/unreal-engine-5-8-is-now-available>
- Unity Perception discontinued: <https://github.com/Unity-Technologies/com.unity.perception>
- Isaac Sim requirements (Linux/Windows, RTX ≥ 4080, 16 GB VRAM, GPUs without RT cores unsupported):
  <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html>
- Infinigen: <https://infinigen.org/>; Infinigen Indoors: <https://www.cgchannel.com/2025/06/open-source-tool-infinigen-indoors-generates-procedural-3d-interiors/>
- Everything else is cited in the project's own reports (00–08) and dataset READMEs referenced above.
