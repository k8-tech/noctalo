# 10. Keypoint schema study (K1)

Date: 2026-12-15. Author: Claude (K1 agent), for Lex. Brief: `research/09_agent_plan.md` §3 K1.
Machine-readable output: `research/k1/schema_candidates.json` (sets, flip pairs, skeletons, per-source maps, OKS sigma priors).

Conventions: links in this report were opened on 2026-12-15 unless marked "not verified". Guesses are marked
[ENGINEERING ESTIMATE]. Numbers labelled "measured" were computed in this session from files in the project folder
(`datasets/…`) with scripts in the agent container (not copied to the project folder because of the space limit; the
method is described next to each number so K2 can repeat it).

---

## Contents

1. [Answer in one screen](#1-answer-in-one-screen)
2. [What was checked](#2-what-was-checked)
3. [Union table of landmarks](#3-union-table-of-landmarks)
4. [Schema facts and conflicts found in the files](#4-schema-facts-and-conflicts-found-in-the-files)
5. [Behaviour → feature → keypoint](#5-behaviour--feature--keypoint)
6. [Pixel size on the target cameras (theory, for K2)](#6-pixel-size-on-the-target-cameras-theory-for-k2)
7. [Annotation cost, reliability and the OKS sigma protocol](#7-annotation-cost-reliability-and-the-oks-sigma-protocol)
8. [Candidate sets](#8-candidate-sets)
9. [Recommendation: master, training, annotation](#9-recommendation-master-training-annotation)
10. [Definitions of the new points (spec §2 style)](#10-definitions-of-the-new-points-spec-2-style)
11. [Spec edits](#11-spec-edits)
12. [Hand-over to K2, K3, G3, G4, D1, E1](#12-hand-over-to-k2-k3-g3-g4-d1-e1)
13. [Not verified](#13-not-verified)
14. [Decisions needed](#14-decisions-needed)
15. [Sources](#15-sources)

---

## 1. Answer in one screen

| Question | Recommendation | Main reason |
|---|---|---|
| (a) **Master** set written by the generator | **S37** = S22 + `neck_base`, `l/r_elbow`, `l/r_tuber_coxae`, `l/r_hind_fetlock` (= S29) + `l/r_front_fetlock`, `l/r_ischium`, `l/r_hind_heel`, `throat`, `mid_back`; plus 3D world coordinates of every point and per-hoof contact flags in truth JSON | Synthetic labels are free; every point maps to at least one external schema or one behaviour feature; 3D truth lets K2 measure behaviour signals without 2D foreshortening |
| (b) **Training** set the pose model predicts | **S29** = S22 + `neck_base`, `l/r_elbow`, `l/r_tuber_coxae`, `l/r_hind_fetlock` (indices 22–28 appended, 0–21 unchanged) | The 7 new points either turn existing real labels from v=0 into supervision (AP-10K/APTv2 `neck` and `shoulder`: ~3.7k horse instances; Horse-30 `Elbow`, `Hip`, fetlocks: ~6k frames each) or carry the only pelvis/fetlock signal for "unstable"; K3 ablates S22 vs S29 vs S37 |
| (c) **Annotation** set humans label on real stall frames | **S15** = Martin-Cirera 9 (nose, withers, tail_base, 2 ear tips, 4 hooves) + poll + croup + 2 hocks + 2 tuber coxae | Keeps Martin-Cirera and stall-team 8 exports exact (both are subsets), adds the pelvis points that the unstable hypotheses need and the hocks (large, visible from above, part of the hind-leg-rest signal); 15 points instead of 29 roughly halves label time [ENGINEERING ESTIMATE] |

What the literature says about "unstable" (details §5):
- Nowak et al. 2024 define *unstable resting* as stationary (fewer than 3 steps, not eating) with small restless movements:
  shifting weight, swaying, nodding; and *weight shifting* as "frequent shifting of the primary weight-bearing limb or
  limbs with or without lifting the hooves". Weight shifts per hour rise with pain (median 2 / 3 / 13 per hour, p < 0.001).
  Martin-Cirera 2024 (9 points, no pelvis or fetlock) got the lowest F-score for unstable and high confusion with resting.
- The Equine Discomfort Ethogram (Torcivia & McDonnell 2021) separates *shifting weight / resting limb*, *prolonged resting
  of limb* (hoof resting on the toe), *pointing* (one forelimb consistently extended), *camping under*, *parking out*,
  *pawing*, *stepping in place* and *looking*. Resting a hind limb is normal at standing rest; prolonged or frequent
  alternation is the discomfort sign.
- Pelvis measurement in gait analysis uses the left and right tubera coxarum ("hip hike", Starke & May 2022) and the
  midline between the tubera sacrale (Rhodin et al. 2018, with poll and withers). These are trot studies; **no source
  found that measures hip drop of a standing horse resting a hind leg** — K2 must measure it on synthetic truth.

Pixel size (§6, theory, PFERD-sized horse): on ME06 640×480 an eye is ~3–6 px, an ear tip ~2–6 px, a fetlock ~5–7 px,
a hoof ~6–10 px, a tuber coxae ~7–16 px; the two tubera coxarum are 15–80 px apart; a 5 cm hip drop moves a tuber
coxae by only **3–5 px**. On a 1080p 2.8 mm corner camera the same drop is 11–19 px, on 4MP 15–27 px.
So on ME06 the pelvis signal is at the level of keypoint noise per frame and can only work averaged over time; on
1080p/4MP corner cameras it is comfortably above it [ENGINEERING ESTIMATE until K2 measures].

---

## 2. What was checked

| Input | How it was used |
|---|---|
| `noctalo-22-labelling-spec.md` v0.5 | current 22 points, visibility rules, skeleton |
| `datasets/keypoint_mapping.md`, `keypoint_maps.json`, `_preview/09_keypoint_indices.jpg` | existing maps; per-source maps for indices 0–21 copied unchanged into `k1/schema_candidates.json` |
| `research/05` §1.2, `07` §2–3, `08` §1 and §3.5–3.6, `00_SUMMARY.md` | model schemas, stall papers, stall-team posture fields, real-frame facts |
| `BE_106082.pdf` (Martin-Cirera 2024), `Mu_…CVPR_2020_paper.pdf` | read with `pdftotext` (definitions, counts, per-point PCK) |
| `datasets/horse30/` | extracted the 32 DLC CSVs (archive streamed to the agent container); per-point label counts over 8,114 frames |
| `datasets/animal_pose/keypoints.json` | per-point counts on 960 horse instances |
| `datasets/aptv2_annotations/` | per-point counts on 3,518 horse instances; geometry of AP-10K `neck` |
| `datasets/awa_pose_horse/` | per-point counts on 317 horses; geometry of SuperAnimal-style `neck_base`, `neck_end`, `back_base`, `back_end` |
| `datasets/pferd/ID_1/C3D_DATA` | one trial (`20201128_ID_1_0002.c3d`) read with the `c3d` package: 131 marker labels, body-frame positions (21 samples at 1 Hz) |
| Configs on GitHub (raw files) | MMPose `ap10k.py`, `animalpose.py`, `horse10.py`, `coco.py`; DLC `superanimal_quadruped.yaml`, `conversion_table_quadruped.csv`; pycocotools `cocoeval.py`; Ultralytics pose `val.py`, `metrics.py` |
| `varen` 1.1.3 wheel (PyPI) | `vertex_ids.py` (VAREN surface keypoints) |
| Web literature | §15 |

---

## 3. Union table of landmarks

Counts are **horse instances with the point labelled (v>0) on real images** unless marked. "MC" = Martin-Cirera 2024
(not public). AP-10K per-point counts were not computed (archive not in the project); AP-10K split1 has 217 horse
instances in 160 images (`datasets/ap10k_yolo/README.md`). APTv2 frames are video clips, so its counts are strongly
correlated.

| NOCTALO name | Anatomical definition | Sources (their name) and horse counts | Conflicts / notes |
|---|---|---|---|
| l_eye, r_eye | centre of the eye | AP-10K / APTv2 `left_eye` 2,777 / `right_eye` 2,531; Animal-Pose 616 / 614; Horse-30 `Eye` 6,250 (one side); AwA 234 / 235; PFERD `L/R_Temple` (approx) | Horse-30 has one eye only |
| nose | midpoint between the nostrils | AP-10K/APTv2 2,889; Animal-Pose 867; Horse-30 `Nose` 6,403; AwA 312; MC `Nose` 5,055 ("area including the nose bridge and mouth"); Giannone `muzzle` | Mu/TigDog has `chin`, not nose |
| neck (poll) | top of the head–neck junction between the ear bases | PFERD `C_Poll` (see §4: absent in the trial read); stall-team `poll`; Giannone `head` (check) | no real 2D set has it; AP-10K `neck` is a **different** landmark |
| **neck_base** (new) | centre of the neck at its root (cranial edge of the scapula, mid-depth of the neck) | AP-10K/APTv2 `neck` 3,045; SuperAnimal `neck_end` ≈ (AwA 280) | AP-10K neck median 0.32 along eye→root_of_tail (§4); SA `neck_base` is ambiguous |
| throat (new, master) | throatlatch: ventral junction of head and neck | Animal-Pose `throat` 811; AwA `throat_base` 293 | — |
| l_ear, r_ear | ear tip | Animal-Pose 765 / 757 (mmpose calls them `EarBase`, our mapping says tip: check); AwA `earend` 287 / 296; MC "edge of the ear" 4,845 / 4,746; PFERD `Ear_Top` | three different definitions in the wild |
| withers | highest point of the withers | Animal-Pose 770; Horse-30 `Wither` 6,201; AwA `back_base` 253; MC 5,819; Giannone | SA `back_base` sits at 0.41 ear→tail on AwA = withers |
| mid_back (new, master) | dorsal midline at the lowest point of the back | AwA/SA `back_middle` 233; PFERD `C_Back_3`; VAREN `middle_back`; Jahn 2026 calves `back1–3` | needed only for hunched back / camping under |
| croup | highest point of the croup (tubera sacrale region) | PFERD `C_Back_5` (approx); none in real 2D sets | SA `back_end` is at 0.97 ear→tail = tail-base region, not croup |
| tail_base | dorsal root of the tail | AP-10K/APTv2 `root_of_tail` 2,916; Animal-Pose 548; AwA 184; MC `Tail` 5,883; PFERD `C_Tail_1` | Horse-30 has none (`Ischium` is not tail base) |
| tail_tip | end of the tail hair | AwA/SA `tail_end` 159; VAREN `tail_tip` (mesh end) | moves with wind/flies; long hair |
| **l/r_tuber_coxae** (new) | point of the hip: dorsolateral prominence of the wing of the ilium | Horse-30 `Hip` 5,959 (near side only); PFERD `L/R_Pelvis_1` (identified from geometry, §4) | "hip" name clash: AP-10K `hip` = stifle, PFERD `HipJoint` = hip joint |
| l/r_ischium (new, master) | point of the buttock (tuber ischii) | Horse-30 `Ischium` 6,042 (near side); PFERD `L/R_Pelvis_2` (check); VAREN `l/rposterior` (check) | — |
| l/r_shoulder | point of the shoulder (shoulder joint) | Horse-30 `Shoulder` 6,113 (near side); Mu `l_shoulder` (check); PFERD `ShoulderJoint` | AP-10K `shoulder` on horses is the elbow |
| **l/r_elbow** (new) | point of the elbow (olecranon) | AP-10K/APTv2 `shoulder` 2,869 / 2,789; Animal-Pose `front_elbow` 610 / 585; Horse-30 `Elbow` 6,158 (near side); AwA `front_*_thai` ~210; PFERD `ElbowJoint` | DLC conversion table maps AP-10K shoulder and Animal-Pose front elbow to the same SA point |
| l/r_carpus | carpus ("knee") | AP-10K/APTv2 `elbow` 2,863 / 2,844; Animal-Pose `front_knee` 686 / 674; Horse-30 `Nearknee`/`Offknee` 6,105 / 6,250; AwA `front_*_knee` ~188 | — |
| **l/r_front_fetlock** (new, master) | centre of the fetlock (metacarpophalangeal) joint | Horse-30 `Nearfrontfetlock` 6,328 / `Offfrontfetlock` 6,251; PFERD `LF/RF_FetlockJoint`; VAREN `l/rfront_sesamoid` (approx) | — |
| l/r_front_hoof | front of the coronet | AP-10K/APTv2 `front_paw` 2,795 / 2,799; Animal-Pose 619 / 602; Horse-30 `foot` 6,417 / 6,299 (ground contact); AwA ~165; MC "cranial point of the hoof" 4,796 / 4,793; PFERD `Hoof_Front` | 3 placements: coronet / toe / ground contact (a few cm apart) |
| l/r_stifle | stifle joint | AP-10K/APTv2 `hip` 2,723 / 2,557; Animal-Pose `back_elbow` 473 / 465; Horse-30 `Stifle` 6,004 (near); AwA `back_*_thai` ~161 | — |
| l/r_hock | hock (tarsal) joint centre | AP-10K/APTv2 `knee` 2,761 / 2,705; Animal-Pose `back_knee` 631 / 623; Horse-30 `hindhock` 5,500 / 6,151; AwA ~170; PFERD `HockJoint`, `PointOfHock`; VAREN `calcaneous` (point of hock) | point of hock ≠ joint centre (~10 cm) |
| **l/r_hind_fetlock** (new) | centre of the hind fetlock (metatarsophalangeal) joint | Horse-30 `Nearhindfetlock` 5,959 / `Offhindfetlock` 6,207; PFERD `LH/RH_FetlockJoint` | VAREN has no hind fetlock vertex |
| l/r_hind_hoof | front of the coronet | AP-10K/APTv2 `back_paw` 2,680 / 2,644; Animal-Pose 557 / 558; Horse-30 `foot` 6,096 / 6,292; MC 4,169 / 4,416; PFERD `Hoof_Front` | as front hoof |
| l/r_hind_heel (new, master) | bulb of the heel at the back of the hoof | PFERD `LH/RH_Hoof_Back`; VAREN `back_*_foot_back` | synthetic / mocap only |
| (not adopted) girth, midshoulder | Horse-30 `Girth` 6,226, `Midshoulder` 6,168 | — | no behaviour feature needs them |
| (not adopted) jaw, mouth corners, ear bases, antlers, belly, body sides | SuperAnimal 39 | — | face points unusable at CCTV size (§6); body-side points have no anatomical anchor |

Other schemas, for reference: TigDog 19 = eyes (2), chin, shoulders (2), legs (12), hip (1), neck (1) (Mu 2020 §4.1, they drop
neck); Kil 2020 = nose, withers, tail; Giannone 2026 = muzzle, head, withers, tail, 2 front and 2 hind "points", placed
"at the outermost visible edge"; stall-team 8 = nose, poll, withers, tail base, 4 hooves; VAREN = 38 joints plus ~40
named surface vertices (`vertex_ids.py`), including front sesamoids, calcanei, heels, ear tips and bases, tail start,
half tail and tail tip, `tip_of_head`, `middle_back`, `l/rposterior`; no tuber coxae vertex.

---

## 4. Schema facts and conflicts found in the files

1. **AP-10K `neck` = neck root** (measured on 1,867 APTv2 horse instances with eyes, tail root, neck and shoulder labelled):
   median position along eye→root_of_tail **0.32** (IQR 0.28–0.37), almost on that line (0.05 body lengths towards the
   legs). The AP-10K "shoulder" (= elbow) sits at 0.41. On the PFERD horse the base of the neck in front of the scapula
   lies at 0.29–0.32 of eye→tail base and the withers at 0.42. So AP-10K `neck` supervises a **neck_base** point, not our
   poll. Its spread across horses is large (IQR ≈ ±0.045 of body length, ~10 cm), so it needs a large OKS sigma.
2. **SuperAnimal-Quadruped `neck_base` is a merged landmark.** The DLC conversion table maps AP-10K `neck` → SA `neck_base`,
   but on the AwA-Pose horses (one of SA's sources) `neck_base` sits just behind the poll (median 0.10 along ear base→tail
   base, 173 horses) and `neck_end` at the neck root (0.37). Do not use SA `neck_base` as a teacher for either `neck` or
   `neck_base` without checking on 20 frames.
3. **SA `back_end` is not croup**: 0.97 along ear→tail base on AwA horses (tail-base region). SA `back_base` = withers (0.41).
4. **DLC conversion table confirms our AP-10K shoulder finding**: `left_shoulder` (AP-10K), `left_front_elbow` (Animal-Pose),
   `L_F_Elbow` (StanfordDogs) and Horse-10 `Elbow` all map to SA `front_left_thai`. AP-10K `elbow` (our carpus) is not
   mapped at all.
5. **Horse-30 side convention is inconsistent in the DLC table**: `Eye` → `right_eye` but `Nearfrontfoot` → `front_left_paw`.
   Our own check (keypoint_mapping.md finding 6) says near = left. D1 should keep near = left.
6. **Animal-Pose ears**: MMPose `animalpose.py` names them `L_EarBase`/`R_EarBase`; `keypoint_mapping.md` says they are at
   the ear top. Re-check on 20 horse images before mapping to `l/r_ear` (tip). The MMPose Animal-Pose sigma list also looks
   misaligned with its names (EarBase 0.026/0.035, Nose 0.035, Throat/TailBase/Withers 0.10): do not reuse it.
7. **PFERD poll marker**: trial `20201128_ID_1_0002.c3d` has 131 labels and no `C_Poll` (marker number 1 is missing;
   `C_Forehead_2` is present). `keypoint_maps.json` maps index 3 to `C_Poll`. D1/G3 must check other trials and subjects;
   fallback: mean of the two ear-base markers [ENGINEERING ESTIMATE].
8. **PFERD pelvis markers** (body frame, origin between the hip-joint markers, median over 21 samples of one trial):
   `L_Pelvis_1` is 45 cm cranial, 26 cm lateral, 1.66 m high (back line 1.75 m) → **tuber coxae**; the two are 50 cm apart.
   `L_Pelvis_2` is 15 cm caudal, 10 cm lateral, 1.49 m high → probably tuber ischii, **check**. `L_Croup_1/2` are lateral
   croup markers, not the midline croup.
9. **"Hip" means three things**: AP-10K `hip` = stifle; Horse-30 `Hip` = tuber coxae; PFERD `HipJoint` = coxofemoral joint.
   The spec needs a glossary line (§11).
10. **Hoof point**: NOCTALO = front of the coronet, MC = "cranial point of the hoof", Horse-30 `foot` = ground contact,
    Giannone = "outermost visible edge". Differences are a few cm (2–4 px on 1080p, ~1–2 px on ME06), below annotation
    noise for most frames but systematic, so evaluation on external sets should use a larger sigma for hooves.
11. **Ultralytics** (main branch read today) now reads `kpt_oks_sigmas` from the data yaml (`pose/val.py` lines 92–97) and uses
    `area = bbox_w·bbox_h·0.53` for OKS (line 164). `00_SUMMARY` C5 described the older 1/K default; re-check on the pinned
    version.

---

## 5. Behaviour → feature → keypoint

Classes are Martin-Cirera / Nowak (feeding/foraging, resting, lying, moving, unstable) plus the stall-team posture
fields (08 §1). "3D truth" = generator world coordinates; "2D" = what the pose model gives on real video.

| Behaviour / field | Separating features | Keypoints needed | Evidence |
|---|---|---|---|
| Feeding / foraging | nose low (nose–withers vertical gap in 3D; nose image position below withers/hoof line in 2D); nose inside feeder / hay zone polygon; small head movements with chewing; step bouts while foraging | nose, poll, withers (+ hooves as ground reference) | Nowak 2024 definition (eating, foraging, nibbling, sniffing food on the ground or in a feeder); 08 §3.5 head thresholds; Jahn 2026 calves "muzzle in feeder" proxy (07 §2.4) |
| Resting (standing) | no displacement of withers/croup; low speed of all points over the window; head mid/low; one hind hoof may rest (normal) | withers, croup, tail_base, nose, poll, 4 hooves | Nowak 2024 ("motionless, not eating, asleep or drowsy, ears and tail can move"); EDE: low head carriage normal in deep rest, resting a hind limb normal at standing rest |
| Lying sternal / lateral | body height near floor (3D); in 2D: hooves close to the trunk or extended, legs folded, withers–croup–hooves geometry; lateral: legs extended in parallel, head on the ground | withers, croup, tail_base, nose, poll, 4 hooves, carpi, hocks | MC 2024 and Nowak 2024 definitions; Giannone 2026 lying recall 0.63 (07 §2.1) |
| Moving / locomotion | centroid displacement over > 3 steps; step events from hoof lifts | withers, croup (centroid), 4 hooves | Nowak 2024: "> 3 steps resulting in a new position"; MC: "> 3 steps in the pen" |
| **Unstable: weight shift between hind legs** | alternation of the resting hind limb: sign changes of the left–right **tuber coxae height difference** (pelvic roll, midline croup as reference); hoof lift or heel lift events; resting-side hock lower and more cranial | **l/r_tuber_coxae**, croup, l/r_hind_hoof, l/r_hock, l/r_hind_fetlock (+ heels in master) | Nowak 2024 weight shifting (events/hour, 2 → 13/h with pain); EDE "shifting weight/resting limb"; pelvis via tubera coxarum in gait (Starke & May 2022) and tubera sacrale (Rhodin 2018). Standing hip drop magnitude: **not found** |
| **Unstable: hind hoof resting on the toe** | fetlock flexion angle (hock–fetlock–hoof); heel higher than toe; resting hoof cranial to the other hind hoof | l/r_hock, **l/r_hind_fetlock**, l/r_hind_hoof (+ l/r_hind_heel) | EDE "prolonged resting of limb: hoof resting on the toe", "cross-legged resting" |
| **Unstable: pointing / one front leg forward** | one front hoof persistently cranial to the other and to the vertical below the withers; carpus extended | l/r_front_hoof, withers, l/r_carpus, (l/r_elbow / shoulder for limb angle) | MC 2024 unstable definition ("put one front leg further forward than the other"); EDE "pointing" |
| **Unstable: small steps on the spot** | hoof displacement events while the withers/croup centroid stays within a small radius; fewer than 3 steps | 4 hooves, withers, croup | Nowak 2024 unstable resting (< 3 steps); MC "moving during unstable"; EDE "stepping in place" |
| **Unstable: swaying / nodding** | lateral oscillation of withers and croup; vertical oscillation of poll and nose | withers, croup, poll, nose | Nowak 2024 unstable resting ("swaying, nodding") |
| Looking at the flank | nose close to the trunk side; head yaw (nose lateral to the withers–croup line); neck bend (poll–neck_base–withers angle) | nose, poll, neck_base, withers, croup / tail_base | EDE "looking" (flank not named); spec §6 `flank_watching` |
| Pawing (spec action) | periodic cranial sweep of one front hoof while the other three hooves are static | l/r_front_hoof, l/r_carpus | EDE "pawing" |
| Camping under / parking out / hunched back | hoof positions relative to the vertical below withers / croup; back line curvature | 4 hooves, withers, croup, mid_back | EDE "camping under", "parking out" |
| Head up / mid / down (stall-team) | nose (or poll) height relative to withers (3D); in 2D the ratio nose–withers vs withers–croup and nose image position | nose, poll, withers, croup | 08 §3.5 (proposal down < 0.35, up > 0.75 of withers height) |
| Standing head-down vs lying, from above (stall-team hardest case) | visible lower-leg segments (carpus/hock → hoof length in image), hooves spread under the trunk vs folded; nose on floor while withers stays high (needs body-length scale) | nose, poll, withers, croup, carpi, hocks, 4 hooves (v flags matter); silhouette mask helps | 08 §1 (stall-team variant A/C); hypothesis, K2 to test |
| Events lie-down / get-up / roll | fast change of the lying features; roll: left/right pairs swap image sides (ears, hooves, tubera coxarum) | all paired points; withers, croup | 08 §1, §3.5 |

Hypotheses from the brief, status after the literature pass:
- *Hind-leg resting shows as hip drop and needs left/right pelvis points*: supported indirectly. The midline points
  (croup, tail_base) cannot show pelvic roll; gait research measures the left and right tubera coxarum separately. The
  size of the drop at standing rest is not published in anything I found → K2 measures it on v0.11m truth
  (motion engine "weight shift with hip drop").
- *Toe-resting shows as fetlock flexion*: plausible and the EDE describes the posture; no quantitative CV study found.
  Note that end-on to the camera the fetlock and hoof project to the same pixel (§6), so the heel/toe height is the more
  robust 3D signal; in 2D only side-ish views carry it.
- *Pointing needs both front hooves + withers*: consistent with MC and EDE definitions.
- *Head-down standing vs lying needs nose, poll, withers and visible hooves*: consistent with stall-team; untested.

---

## 6. Pixel size on the target cameras (theory, for K2)

**Model.** Pinhole + radial mapping r = f·[(1−a)·tanθ + a·θ] (the generator's lens family, 08 §3.1). Horse dimensions from
PFERD subject 1 (withers 1.75 m, tubera coxarum 0.50 m apart, landmark positions from marker medians); landmark region sizes
[ENGINEERING ESTIMATE]: eye 5 cm, ear tip 4 cm, nose 10 cm, poll 8 cm, tuber coxae 10 cm, elbow 8 cm, fetlock 9 cm,
hoof 12 cm, tail tip 10 cm. "Feature px" = region size × local image scale (geometric mean of the two singular values of
the projection Jacobian); self-occlusion is ignored. Box 4×4 m.

Cameras:
- **ME06**: 640×480, above the front wall, 3.0 m high, 0.1 m outside, tilted 55° down; HFOV 125°, a = 0.75 (mid of the
  08 §3.1 ranges 115–135°, a 0.6–0.9; the extremes change sizes by about ±10 %). Horse centre 1.0 m (near) or 3.2 m (far)
  into the box.
- **1080p 2.8 mm**: 1920×1080, HFOV 103° (Hikvision DS-2CD2023G0-I datasheet: 103° H / 59° V / 118° D, 1/2.8"),
  a = 0.15 (mild barrel) [ENGINEERING ESTIMATE], corner, 2.6 m high, aimed at the box centre 0.8 m above the floor;
  horse centre 1.8 m (near) or 4.2 m (far) from the corner horizontally.
- **4MP 2.8 mm**: 2688×1520, HFOV 103° (Hikvision DS-2CD2143G2-IU datasheet: 103° / 55° / 122°, 1/3"), same mount.
- Orientation: side-on (body perpendicular to the view direction) and end-on (body along it).

Sanity check against real frames: real day horse ≈ 5 % of the ME06 frame (00_SUMMARY §1). The model gives 7.2 % (far,
side-on) and 2.5 % (far, end-on), 8–15 % near. Real horses are therefore at the far half of the box or smaller than the
PFERD warmblood; **use the "far" rows as typical for ME06** and scale sizes by ≈0.85 for a 5 % horse.

| Camera / position / orientation | horse bbox (px, % frame) | eye | ear tip | nose | poll | tail tip | tuber coxae | elbow | front fetlock | hind fetlock | front hoof | hind hoof | TC L–R distance | 5 cm hip drop | hind fetlock→hoof | front hoof 10 cm forward |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ME06 near side-on | 332×137 (14.8 %) | 6.2 | 5.6 | 11.0 | 11.1 | 8.9 | 13.0 | 7.9 | 7.1 | 7.1 | 9.2 | 9.1 | 55 | 4.6 | 13.5 | 7.5 |
| ME06 near end-on | 81×304 (8.0 %) | 4.5 | 3.9 | 8.0 | 7.8 | 11.2 | 15.9 | 7.4 | 6.9 | 8.5 | 8.7 | 10.5 | 80 | 4.0 | 10.9 | 6.2 |
| ME06 far side-on | 185×120 (7.2 %) | 3.6 | 3.1 | 6.9 | 6.2 | 6.1 | 7.2 | 5.0 | 5.0 | 5.0 | 6.6 | 6.5 | 15 | 3.4 | 10.2 | 5.4 |
| ME06 far end-on | 47×166 (2.5 %) | 2.9 | 2.4 | 5.3 | 4.8 | 7.5 | 8.2 | 4.8 | 4.8 | 5.9 | 6.2 | 7.5 | 41 | 3.7 | 0.4 | 3.1 |
| 1080p near side-on | 1016×601 (29 %) | 23 | 20 | 40 | 37 | 32 | 45 | 30 | 28 | 29 | 36 | 38 | 99 | 18.8 | 58 | 29 |
| 1080p near end-on | 272×864 (11 %) | 13 | 11 | 22 | 21 | 52 | 47 | 22 | 23 | 36 | 29 | 44 | 233 | 19.2 | 29 | 17 |
| 1080p far side-on | 511×366 (9 %) | 11 | 9 | 20 | 17 | 18 | 21 | 15 | 16 | 16 | 20 | 21 | 24 | 10.6 | 35 | 17 |
| 1080p far end-on | 129×438 (2.7 %) | 8 | 7 | 15 | 13 | 22 | 22 | 13 | 14 | 17 | 18 | 22 | 107 | 10.8 | 8 | 7 |
| 4MP near side-on | 1423×841 (29 %) | 32 | 28 | 56 | 52 | 45 | 63 | 42 | 40 | 41 | 51 | 54 | 139 | 26.4 | 81 | 40 |
| 4MP near end-on | 380×1214 (11 %) | 18 | 15 | 31 | 30 | 72 | 66 | 31 | 32 | 51 | 40 | 61 | 326 | 26.9 | 41 | 24 |
| 4MP far side-on | 715×512 (9 %) | 15 | 13 | 28 | 24 | 25 | 30 | 21 | 22 | 22 | 28 | 29 | 34 | 14.8 | 49 | 23 |
| 4MP far end-on | 181×613 (2.7 %) | 11 | 9 | 20 | 18 | 30 | 31 | 18 | 19 | 24 | 25 | 31 | 149 | 15.1 | 11 | 10 |

Local scale at the withers: ME06 0.7–1.5 px/cm; 1080p 1.9–4.2 px/cm; 4MP 2.6–5.8 px/cm.

What it means [ENGINEERING ESTIMATE, K2 to measure]:
- **ME06**: eyes and ear tips are 2–6 px; fetlocks 5–7 px and only 0–13 px from the hoof; a 5 cm hip drop is 3–5 px; a
  10 cm pointing step is 3–7 px. With real-frame pose errors in our current models of tens of px (METRICS.md, nose and
  tail_base ~100 px) and a PCK@0.05 tolerance of ~11 px for a 220 px box diagonal, single-frame pelvis and fetlock signals
  are below the noise. They can still help as **time-aggregated** features (median over a 5–30 s window of the left–right
  difference) and through the model's learned shape prior. Eyes: keep only for AP-10K compatibility.
- **1080p / 4MP corner**: every landmark ≥ 7 px even far end-on; hip drop 11–27 px; the extra points are resolvable.
- The fetlock adds information only where the lower leg is seen from the side; end-on it coincides with the hoof.
- Head-down feeding at the front wall puts the head **under** ME06 (nadir region): strong foreshortening, nose and poll
  close together. K2 should include that case.

K2 hand-over: re-measure these numbers on v0.11m truth (projected landmark regions, not spheres), per camera profile, and
add the per-frame visibility rate of each candidate point.

---

## 7. Annotation cost, reliability and the OKS sigma protocol

What the literature reports:

| Source | Annotation process | Reported error |
|---|---|---|
| AP-10K (Yu et al. 2021) | 13 trained annotators, three rounds of cross-checking and correction, ~3 months | no per-keypoint error; its OKS sigmas (MMPose `ap10k.py`) are the COCO **person** values reused by analogy (eyes 0.025, nose 0.026, neck/tail 0.035, shoulders 0.079, elbows 0.072, front paws 0.062, hips 0.107, knees 0.087, back paws 0.089) |
| Horse-10/30 (Mathis et al. 2021) | one expert labeller, DeepLabCut | none; errors normalised by eye–nose distance, PCK@0.3 of that length |
| SuperAnimal (Ye et al. 2024) | merged datasets | sigmas: the 17 AP-10K values for shared points, 0.067 for the rest; notes annotator bias between datasets |
| DeepLabCut (Mathis et al. 2018) | one labeller twice, > 1 month apart (mice) | 2.69 ± 0.1 px RMSE on 640×480 / ~800×800 crops |
| Martin-Cirera 2024 | COCO Annotator, 6,000 images, 27 horses | no inter-annotator error; nose and ears had the lowest PCK; overall PCK@0.2 94.17 % |
| Giannone 2026 | one trained operator | none |
| COCO (keypoints eval page) | 5,000 redundantly annotated val images | σᵢ² = E[dᵢ²/s²] per keypoint, κᵢ = 2σᵢ; human OKS ≈ 75 % / 95 % / 98.7 % above 0.88 / 0.61 / 0.32 |
| NOCTALO real labels (00_SUMMARY §2) | AI labels, two passes | mean OKS 0.57 between passes; noise 10–23 % of body length |

No published inter-annotator keypoint error for horses was found. Our priors are therefore COCO/AP-10K values for the
AP-10K points and [ENGINEERING ESTIMATE] values for the rest (listed per point in `schema_candidates.json`
`oks_sigma_prior`: e.g. tuber coxae 0.079, fetlocks 0.062, neck_base 0.107, tail_tip 0.107).

**Protocol to derive NOCTALO sigmas (COCO method)**
1. Frames: ≥ 50 real frames (target 100), never adjacent frames of one clip; stratified by camera (ME06 day, ME06 night
   IR, corner/Wyze), posture (standing, head down, sternal, lateral) and rug / no rug; ≥ 5 horses.
2. Two annotators label independently with the annotation guide (S15, and S29 on a 30-frame subset); one annotator
   repeats 25 frames after ≥ 2 weeks (intra-rater). Blind to each other and to model predictions.
3. Per keypoint i, over horse instances where both labels have v = 2: dᵢ = distance between the two labels,
   s² = area of the visible-horse polygon (or 0.53 × bbox area, to match Ultralytics); σᵢ² = mean(dᵢ²/s²) / 2 for two
   annotators (each label is one noisy sample, so the pairwise variance is twice the per-annotator variance — state the
   choice in the paper; COCO compared against the mean of many annotators).
4. 1,000-sample bootstrap over frames for 95 % CI; points with < 30 valid pairs keep the prior.
5. Also report visibility agreement per point (Cohen's κ on v ∈ {0,1,2}) and the rate of left/right swaps (count swaps
   separately: they are not Gaussian noise).
6. Write `kpt_oks_sigmas` (pycocotools convention: the array is σᵢ; the code uses (2σᵢ)²) into the data yaml.

**Cost** [ENGINEERING ESTIMATE]: 2–4 s per clear point, 5–10 s per occluded/ambiguous point (deciding v=1 vs 0).
S15 ≈ 45–75 s per horse, S29 ≈ 1.5–3 min, S37 ≈ 2–4 min. With the "many clips, few frames" rule (00_SUMMARY §4) and
~500 frames for stage C, S15 is ~8 h of labelling, S29 ~20 h.

---

## 8. Candidate sets

All sets are ordered name lists in `schema_candidates.json`; S22 ⊂ S29 ⊂ S37 as index prefixes.

| Set | Points | Real external supervision (horse) | Behaviour features supported | Pixel risk on ME06 |
|---|---|---|---|---|
| **S8** stall-team | nose, poll, withers, tail_base, 4 hooves | Animal-Pose 7/8, AP-10K 6/8, Horse-30 6/8, PFERD 8/8 (3D) | posture, head height, moving, steps; no pelvis | low (all ≥ 6 px) |
| **S9** Martin-Cirera | nose, withers, tail_base, 2 ear tips, 4 hooves | Animal-Pose 9/9, AwA 9/9, AP-10K 6/9 | MC baseline (comparability) | ear tips 2–6 px |
| **S13** stall core | S9 + poll, croup, 2 hocks | as S9; croup synthetic only | + head up/down, hind-limb flexion, lying geometry | low |
| **S15** annotation | S13 + 2 tuber coxae | + Horse-30 `Hip` (near side) | + pelvic roll (weight shift) | TC 7–16 px; hip drop 3–5 px |
| **S22** current | AP-10K 17 + ears, withers, croup, tail_tip | AP-10K 13, Animal-Pose 17, Horse-30 12 | all except pelvis / fetlock signals | eyes, ears, tail tip |
| **S29** training | S22 + neck_base, 2 elbows, 2 tuber coxae, 2 hind fetlocks | adds AP-10K/APTv2 neck (3,045) and shoulder→elbow (~2,800 per side), Animal-Pose front elbow (~600), Horse-30 Elbow, Hip, hind fetlocks (~6,000 each, one side for Elbow/Hip) | + pelvic roll, toe-resting, neck bend (flank watching) | fetlocks 5–7 px, merge with hoof end-on |
| **S37** master | S29 + 2 front fetlocks, 2 ischia, 2 hind heels, throat, mid_back | front fetlocks and ischium from Horse-30; heels, mid_back only PFERD/VAREN/synthetic | + heel lift, hunched back, camping under | synthetic only, no risk to training |

Every point has either an external label source or a behaviour feature (§3, §5). Points kept mainly for comparability:
l/r_eye (AP-10K order, MC/Horse-30 evaluation), l/r_shoulder (AP-10K index slots, Horse-30 `Shoulder`), throat
(Animal-Pose). tail_tip has no behaviour use in §5 except tail swishing (spec §6 action) and is kept for that.

---

## 9. Recommendation: master, training, annotation

**(a) Master = S37 + extras in truth JSON.**
- Write all 37 points with 2D, v (ray-cast rule) and `v_annot` (08 §3.6), and also **3D world coordinates** and the
  camera-frame depth of every point. 3D truth makes pelvic roll, hoof lift and heel lift directly measurable for K2/G3
  without the 2D ambiguity.
- Add per-frame derived truth that costs nothing in the generator and labels the "unstable" sub-behaviours: per-hoof
  ground contact and load flag (resting / weight-bearing), hoof pitch (toe vs heel height), pelvis roll angle (from the
  tubera coxarum), head height relative to withers, and the motion-engine behaviour tag (weight_shift, toe_rest, point,
  paw, step_in_place).
- The YOLO txt keeps the training set (S29 after the decision; S22 until then).

**(b) Training = S29** (indices 0–21 unchanged, 22–28 appended).
- Gains: real supervision instead of v = 0 for AP-10K `neck` and `shoulder` (now `neck_base` and `elbow`), Horse-30 `Hip`,
  `Elbow` and hind fetlocks; the only points that can carry the pelvis and toe-resting signal.
- Risks: on ME06 the new lower-leg points are 5–7 px; external pelvis labels are one-sided (Horse-30 near side only);
  `neck_base` has a fuzzy definition (large sigma). Mitigation: per-source schema masks (09 §2 gotcha) and K3 ablation.
- K3 must compare S22 vs S29 vs S37 on (1) PCK per point on real test and (2) **behaviour macro-F1 / unstable F1** — the
  schema should be chosen on behaviour, not on PCK.

**(c) Annotation = S15** for bulk real labels.
- Exports S9 (Martin-Cirera) and S8 (stall-team) exactly.
- For the frozen real test set (E1), label S15 on all frames and the S29 extras (neck_base, elbows, hind fetlocks, eyes,
  shoulders, carpi, stifles, ears already in S15) on a ≥ 150-frame subset, so PCK can be reported for every training point.
- Do not ask humans for tail_tip, croup-less midline points or heels: synthetic and mocap cover them.

---

## 10. Definitions of the new points (spec §2 style)

Indices continue the YOLO order of S37. Left/right are the horse's own sides. Synthetic visibility follows spec §3:
joint/bony points use the skin vertex group over the landmark (v = 2 if ≥ 20 % visible); surface points use the 1.5 cm
hemisphere rule. Manual annotation: v = 1 only if the position can be estimated within the width of the landmark
(stall-team rule: hidden legs are not drawn in), otherwise v = 0.

| # | Name | Where to place it | Visibility notes |
|---|---|---|---|
| 22 | neck_base | Centre of the neck where it joins the trunk: on the line from the cranial edge of the scapula forward, halfway between the crest of the neck (mane line) and the lower neck contour. Not the poll (index 3), not the withers. AP-10K/APTv2 `neck` = this point. | region landmark; v = 2 whenever the side or top of the neck root is visible; under a rug neck cover: place on the cover |
| 23, 24 | l_elbow, r_elbow | Point of the elbow (olecranon): the caudal bony prominence at the top of the forearm, at the lower edge of the chest. AP-10K `shoulder` = this point on horses. | from above often under the trunk: v = 1 if the forearm top is visible, else v = 0 |
| 25, 26 | l_tuber_coxae, r_tuber_coxae | Point of the hip: the dorsolateral bony prominence of the wing of the ilium, cranial and lateral to the croup; on a thin horse a visible bump, on a fat horse the corner of the flank–croup outline. Horse-30 `Hip` = this point. Not the hip joint, not the stifle. | well visible from above; with a rug: on the rug over the bump |
| 27, 28 | l_hind_fetlock, r_hind_fetlock | Centre of the hind fetlock joint (between cannon and pastern), at mid-depth of the joint seen from the side; from the front/back: centre of the joint. | v = 1 if hidden by bedding/leg but the hoof and hock are visible and the leg is straight; else v = 0 |
| 29, 30 | l_front_fetlock, r_front_fetlock | Same for the front fetlock. | as 27/28 |
| 31, 32 | l_ischium, r_ischium | Point of the buttock (tuber ischii): the caudal bony prominence on each side below the tail base. Horse-30 `Ischium`. | often under the tail: v = 1 |
| 33, 34 | l_hind_heel, r_hind_heel | Bulb of the heel: back of the hind hoof at the coronet. | synthetic only |
| 35 | throat | Throatlatch: ventral junction of head and neck, behind the jaw. Animal-Pose `throat`. | — |
| 36 | mid_back | Dorsal midline at the lowest point of the back between withers and croup. | rug: on the rug |

Skeleton edges (S37): withers–neck_base–neck; neck–ears, neck–eyes, neck–nose, neck–throat; withers–mid_back–croup–tail_base–tail_tip;
croup–tuber_coxae–stifle–hock–hind_fetlock–hind_hoof–hind_heel; tail_base–ischium; withers–shoulder–elbow–carpus–front_fetlock–front_hoof;
eye–eye, nose–eyes, eye–ear. For subsets, a missing intermediate is skipped (edge to the nearest kept ancestor); exact index
lists are in the json.

---

## 11. Spec edits

Proposed changes to `noctalo-22-labelling-spec.md` (written in English here; the spec is in Russian):
1. §2, AP-10K correspondence: replace "приблизительное" for `neck` and the front leg with: **AP-10K `neck` is a different
   landmark (neck root, our `neck_base`); AP-10K `shoulder` on horses is the elbow (our `l/r_elbow`); AP-10K `elbow` = our
   carpus, `hip` = stifle, `knee` = hock.** Evidence: keypoint_mapping.md findings 1–2, §4 items 1 and 4 here.
2. §2: add rows 22–36 from §10 (or 22–28 if only S29 is adopted) and the skeleton edges; §5: line length becomes
   5 + K×3 (K = 29 → 92 numbers).
3. §2 glossary line: "hip" in external sets = stifle (AP-10K) / tuber coxae (Horse-30) / hip joint (PFERD); "knee" =
   carpus or hock depending on the leg; NOCTALO uses anatomical names only.
4. §2 `croup`: state that it is the midline highest point over the tubera sacrale (gait studies' pelvis marker), and that
   left/right pelvis tilt comes from `l/r_tuber_coxae`.
5. §2 hooves: note the placement difference to Horse-30 (`foot` = ground contact) and MC ("cranial point of the hoof").
6. §2 ears: keep "ear tip"; note that MC labels the ear contour and Animal-Pose may be the ear base (check).
7. §3 manual annotation: adopt the stall-team v rule (v = 1 only if the position is reliably known; hidden legs of a
   lying horse = v = 0) and record `v_annot` in synthetic truth (08 §3.6).
8. §6 actions: add `weight_shift`, `toe_rest`, `pointing`, `step_in_place` as unstable sub-labels (Nowak 2024, EDE), with
   the 5 s minimum for unstable resting (Nowak 2024 counts unstable resting only if > 10 frames at 2 fps; from 07 §2.2,
   the "> 10 frames" detail was not re-checked today).

---

## 12. Hand-over to K2, K3, G3, G4, D1, E1

- **K2**: measure on v0.11m synthetic truth: (1) pixel size and visibility rate per point per camera profile (replaces
  §6 theory); (2) magnitude of the weight-shift signals in 3D and 2D: pelvic roll angle and tuber coxae height
  difference during the motion engine's hip-drop shift, fetlock angle and heel lift during toe-rest, front hoof
  advance during pointing; (3) SNR after adding keypoint noise drawn from the sigma priors; (4) whether croup +
  tail_base + hocks alone recover the weight-shift timing (the null hypothesis for adding tubera coxarum).
- **K3**: ablation S22 / S29 / S37 (+ S9 and S15 trained as small heads for comparability); report behaviour F1 next to PCK.
- **G3 / G4**: write S37 + 3D + contact/pitch/roll truth (§9a); make sure the motion engine produces weight shifts
  at Nowak's rates (2–13 per hour equivalent per clip) and both resting sides equally.
- **D1**: add the new columns from `per_source_maps` (AP-10K neck→neck_base, shoulder→elbow; Animal-Pose front_elbow→elbow,
  throat; Horse-30 Hip, Ischium, Elbow, fetlocks; PFERD markers); check PFERD `C_Poll`, Animal-Pose ear placement and the
  Horse-30 side convention (§4).
- **E1**: real test labels per §9c; sigma study per §7 before reporting OKS-AP.

---

## 13. Not verified

- Hip drop magnitude of a standing horse resting a hind limb: no source found (searched gait and pain-posture literature).
- Bussières et al. 2008 composite pain scale items: only the abstract via a secondary summary page (MadBarn); the HAL record
  was blocked. The weight-bearing item text comes from the modified CPS in Gleerup et al. 2015 (Table 2), which cites
  Lindegaard et al. 2010 (not opened).
- AP-10K per-point horse counts (archive not in the project); APTv2 counts used instead.
- SuperAnimal per-keypoint sigma list: the PMC page rendering gave a list whose values look shifted against names; the
  rule "AP-10K values for shared points, 0.067 otherwise" is from the text.
- PFERD marker identities (`Pelvis_1` = tuber coxae, `Pelvis_2` = ischium) inferred from geometry of one trial of one horse;
  the PFERD marker protocol paper was not opened.
- Animal-Pose ear placement (base vs tip).
- Markerless smartphone lameness study (Animals 2023, 13(3):390): the page says the networks track "pelvis, head and
  hooves" but does not name the keypoints; authors not recorded here.
- Lens distortion parameter of 2.8 mm cameras (a = 0.15) and all region sizes in §6.
- Annotation time per point (§7).

---

## 14. Decisions needed

- Decision needed: master set = S37 (S22 + 15 points) plus 3D coordinates, hoof contact/pitch and pelvis roll in truth JSON — yes / reduce to S29.
- Decision needed: training set = S29 (S22 + neck_base, l/r_elbow, l/r_tuber_coxae, l/r_hind_fetlock), with S22 and S37 as K3 ablations — yes / stay on S22 until K3.
- Decision needed: annotation set = S15 (Martin-Cirera 9 + poll, croup, 2 hocks, 2 tubera coxarum) for bulk labels, S29 extras only on a ≥ 150-frame test subset — yes / other.
- Decision needed: spec v0.6 with the edits in §11 (AP-10K neck/shoulder = different landmarks; new points; v rule; unstable sub-labels).
- Decision needed: run the two-annotator sigma study (≥ 50 frames, §7) before any OKS-AP is reported.

---

## 15. Sources

Opened 2026-12-15 (web) or read from the project folder.

Project files: `noctalo-22-labelling-spec.md`; `datasets/keypoint_mapping.md`, `keypoint_maps.json`, `_preview/09_keypoint_indices.jpg`,
`datasets/*/README.md`, `horse30/horse10.tar.xz.part*` (CSV labels), `animal_pose/keypoints.json`, `aptv2_annotations/APTv2_annotations.zip`,
`awa_pose_horse/annotations_horse/`, `pferd/ID_1/C3D_DATA.tar.gz`; `research/00`, `05`, `07`, `08`, `09`;
`BE_106082.pdf` (Martin-Cirera et al. 2024, Biosystems Engineering 242:154–168); `Mu_Learning_From_Synthetic_Animals_CVPR_2020_paper.pdf`.

Schemas and configs:
- MMPose AP-10K config (17 names, sigmas): https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py
- MMPose Animal-Pose config: https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/animalpose.py
- MMPose Horse-10 config (22 names): https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/horse10.py
- MMPose COCO config (sigmas): https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco.py
- DLC SuperAnimal-Quadruped yaml (39 names): https://github.com/DeepLabCut/DeepLabCut/blob/main/deeplabcut/modelzoo/project_configs/superanimal_quadruped.yaml
- DLC conversion table: https://github.com/DeepLabCut/DeepLabCut/blob/main/deeplabcut/modelzoo/conversion_tables/conversion_table_quadruped.csv
- VAREN package (vertex_ids.py, 38 joints, licence): https://pypi.org/project/varen/ ; https://github.com/silviazuffi/varen
- PFERD code/README: https://github.com/Celiali/PFERD

Papers and pages:
- AP-10K (Yu et al., NeurIPS 2021 D&B): https://ar5iv.labs.arxiv.org/html/2108.12617
- Horse-10 (Mathis et al., WACV 2021): https://ar5iv.labs.arxiv.org/html/1909.11229
- SuperAnimal (Ye et al., Nat Commun 2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880
- DeepLabCut (Mathis et al. 2018), human variability: https://pdf.arxiv.org/pdf/1804.03142
- COCO keypoint evaluation (OKS, sigma derivation): https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/keypoints-eval.htm (= https://cocodataset.org/#keypoints-eval)
- pycocotools `cocoeval.py`: https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py
- Ultralytics pose val / metrics: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/models/yolo/pose/val.py , https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/metrics.py
- Nowak, Martin-Cirera, Jenner, Auer 2024, Front. Pain Res.: https://pmc.ncbi.nlm.nih.gov/articles/PMC11300370/
- Torcivia & McDonnell 2021, Equine Discomfort Ethogram, Animals 11(2):580: https://pmc.ncbi.nlm.nih.gov/articles/PMC7931104
- Dalla Costa et al. 2014, Horse Grimace Scale, PLoS ONE 9(3):e92281: https://pmc.ncbi.nlm.nih.gov/articles/PMC3960217 (face only: 6 facial action units; no posture item)
- Gleerup et al. 2015, An equine pain face (modified composite pain scale, weight-bearing item): https://pmc.ncbi.nlm.nih.gov/articles/PMC4312484 , table https://pmc.ncbi.nlm.nih.gov/articles/PMC4312484/table/tbl2
- Bussières et al. 2008, composite orthopaedic pain scale (abstract via secondary page; key indices palpation response and posture): https://madbarn.com/research/development-of-a-composite-orthopaedic-pain-scale-in-horses
- Starke & May 2022, tubera coxarum visual methods (hip hike), EVJ: https://pmc.ncbi.nlm.nih.gov/articles/PMC9787951
- Rhodin et al. 2018, withers / poll / pelvis symmetry: https://pmc.ncbi.nlm.nih.gov/articles/PMC6175082/
- Smartphone markerless lameness vs mocap (pelvis, head, hooves), Animals 2023 13(3):390: https://www.mdpi.com/2076-2615/13/3/390/htm
- Jobst, Zsoldos, Licka 2024 (trunk markers incl. T16, no tuber coxae; checked as a negative result): https://pub.epsilon.slu.se/id/document/20434245
- Giannone et al. 2026, Vet Q (8 points, one operator): https://pmc.ncbi.nlm.nih.gov/articles/PMC13126938/
- Hikvision DS-2CD2023G0-I datasheet (2.8 mm: 103° H): https://us-legacy.hikvision.com/sites/default/files/data_sheet/vs_ds-2cd2023g0-i_112219na_0.pdf
- Hikvision DS-2CD2143G2-IU datasheet (2.8 mm: 103° H, 2688×1520): https://assets.hikvision.com/prd/public/all/doc/sm000058856/DS-2CD2143G2-IU_Datasheet_20250716.pdf
