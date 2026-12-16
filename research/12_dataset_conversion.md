# 12. External datasets: search v2, conversion to NOCTALO-22 (D1), validation (D2)

Date: 2026-12-15. Briefs D1 + D2 of `09_agent_plan.md` §4, plus a dataset search. Cloud container. All data work was
done in container scratch; the project folder holds only code, labels packed as tar.gz, reports and 3 QA sheets.

Files:

| Path | What |
|---|---|
| `research/d1/convert_external/` | converter package (`common.py`, `aptv2.py`, `ap10k_yolo.py`, `horse30.py`, `animal_pose.py`, `mu2020.py`, `awa_pose.py`, `to_coco.py`, `cli.py`, `maps_extra.json`, `tests/` with fixtures). `pytest` 8/8 green |
| `research/d1/out_labels/` | `<source>_labels.tar.gz` (labels/, masks/, truth_ext/, manifest.csv, data.yaml, provenance/) + `<source>_manifest.csv`. 12 MB total (60 MB unpacked; packed because the 49k small files would be slow on the network mount) |
| `research/d1/fetch_external_v2.sh`, `sources_v2.csv` | Mac download script (small / large / all / list) and the source manifest (28 rows) |
| `research/d2/validate_external.py`, `pferd_reference.py`, `pferd_reference.json` | validator + anatomical reference from PFERD markers |
| `research/d2/d2_report.json`, `keypoint_maps_proposals.json`, `qa_horse30.jpg`, `qa_mu2020.jpg`, `qa_animal_pose.jpg` | validation results, proposed map changes, overlay sheets (24 random + 24 worst each) |

Run (Mac, repo root, after copying the package to `scripts/convert_external/`):
`python -I -c "import sys; sys.path.insert(0,'scripts'); from convert_external.cli import main; main(sys.argv[1:])" aptv2 --ann-dir data/external/aptv2/APTv2/annotations --out data/ext_labels/aptv2`
(`-I` keeps the data folder out of `sys.path`; the same pattern works for every source and for `to_coco`.)

---

## 1. Most important findings

1. **Horse-30 left/right is swapped in `keypoint_maps.json`.** All 5,108 Horse-30 frames that have the eye and a facing
   direction show the horse facing right in the image. A horse facing right shows its **right** side to the camera.
   Four independent sources agree on this: in single-eye, right-facing views the labelled eye is `r_eye` in Animal-Pose
   (192 vs 9), APTv2 (170 vs 7), AwA-Pose (55 vs 2) and Mu 2020 (2,873 vs 22). With the current map (near = left), 5,108 of 5,108
   Horse-30 instances fail the test. With the corrected map (near = right), all 5,108 pass. "Near" in Horse-30 means the camera
   side, not the equestrian near (left) side. The converter uses the corrected scheme `horse30_nearright` (in
   `maps_extra.json`) by default. `--scheme horse30` reproduces the old map. The overlay `qa_horse30.jpg` shows the
   camera-side limbs in blue (right).
   **Decision needed:** accept `horse30` near_side = right in `datasets/keypoint_maps.json` and `keypoint_mapping.md`
   finding 6 (proposal in `d2/keypoint_maps_proposals.json`).
2. **Horse-30: the top-level CSV is in a different pixel scale from the shipped images.** `labeled-data/CollectedData_Byron.csv`
   = per-video CSV / 0.3 (Sample1/0001 nose x: 780.0 vs 234.0). The PNGs in the HF archive are 288×162
   (ChestnutHorseLight 576×324), and only the per-video CSVs match them. The converter reads the per-video CSVs.
   Any earlier overlay that used the top-level CSV on these PNGs is off by 3.3×.
3. **AP-10K neck/shoulders confirmed as different landmarks, now with a real-horse reference.** On APTv2 horses (same
   17-point scheme), mapping everything raw gives shoulder→carpus / carpus→hoof = 0.95 (n = 5,360). PFERD 3D markers give
   1.73 for the shoulder joint and 1.07 for the elbow joint. AP-10K "neck" sits at 0.61 along eye→shoulder. The
   drop of indices 3, 5 and 8 stays.
4. **Mu 2020 left/right order is now verified** (eye/facing test 5,375 consistent vs 156; eye vs limb visibility 5,315 vs 85).
   The bone ratios match PFERD within 13 %.
5. **Search:** no new public stall/box CCTV, night-IR or weight-shifting dataset with labels. Giannone 2026 (Vet Quarterly,
   now on PMC) still has no data availability statement. The "Se-SlowFast" stall dataset (ODHS/STHPB) is "on request".
   Arxiv 2510.17409 (stalls) releases nothing. The most useful new open horse set is **Showground SG Horse** (CEFFYL, HF):
   10 real videos with dense point tracks, visible/occluded flags and SAM3 masks on every frame.

---

## 2. Dataset search (Part 1)

### 2.1 New sources not in reports 03 / 07 / 08

Checked 2026-12-15 (HF API, git ls-remote, WebFetch of the pages). "not verified" = could not open or read it today.

| Name | Link | Licence | Size | Horse content | Keypoints | Behaviour | Route | Value for NOCTALO |
|---|---|---|---|---|---|---|---|---|
| **Showground SG Horse** (CEFFYL, arXiv 2612.11240) | https://huggingface.co/rhodriguerrier/CEFFYL (`showground_benchmark/horse.tar`) | frames CC BY 3.0 (3 seq) / CC BY-SA 3.0 (7 seq) from Wikimedia Commons; annotations "licence to be decided"; repo card CC BY-NC 4.0 | 3,586,826,240 B, sha256 `bb11f117…cfd11` | 10 real videos (show jumping, dressage), 2,108 frames; SAM3 masks every frame | ~6.8 unnamed point tracks per video (nose, ears, knees, tail per paper), visible / occluded / out-of-frame flags every 5th frame | none | HF direct | **Medium.** Real temporal + occlusion evaluation and horse masks for copy-paste. Not a stall view; points unnamed (no NOCTALO map) |
| MegaKPT `animal_pose.zip` | https://huggingface.co/datasets/changshenglu/MegaKPT | "other": non-commercial research/education (card) | 4,698,307,943 B, sha256 `14c135b2…6c41` | unified COCO re-pack of AP-10K, APT-36K, AwA-Pose, Animal Kingdom… with "corrected noisy annotations"; horse share not stated | source schemes + text descriptions | none | HF direct | Low–medium. Can be compared with our AP-10K/APT conversions if their cleaning fixes L/R or neck errors. not verified for horses |
| Hoofed Animals (Oregon State) | https://web.engr.oregonstate.edu/~sinisa/HoofedAnimalsDataset.html → `data/HoofedAnimals.zip` | not stated | 200 images, 715 animals | 6 classes incl. horse; count of horses not stated | none (instance masks) | none | direct (blocked in container) | Low. Small mask set |
| Horse & donkey IRT (Domino et al.) | https://zenodo.org/record/4085075 (`hdthermal_dataset.zip`, md5 `f0cf356fd1dd9ed74019729c849bc4d0`) | CC BY 4.0 | 5.4 MB | thermal images of 16 horses (+18 donkeys), 15 ROIs | none | none | Zenodo (API rate-limited the container today) | Low. Thermal ≠ NIR CCTV; IR appearance reference only |
| Franches-Montagnes treadmill clips | https://data.mendeley.com/datasets/bwfkyvy593 | CC BY 4.0 | not stated | 24 stallions at walk/trot, views from behind, left and front | none | gait / speed | Mendeley (browser) | Low. Gait timing reference |
| Roboflow bataai HorseKeyPoint | https://universe.roboflow.com/bataai/horsekeypoint-f9dwq | CC BY 4.0 | 127 images (304 in the model version) | keypoints, schema not stated | not stated | none | Roboflow (Mac) | Low until the schema is known |
| Roboflow DAI behaivor_hor | https://universe.roboflow.com/dai-agrwq/behaivor_hor | CC BY 4.0 | 345 images | boxes: Foraging_horse, Recumbent_horse, Standing_horse | none | foraging / recumbent / standing | Roboflow (Mac) | Probably the "DAI behavior-horse-duple" set of 08 §4 (same author, 345 images); scene not stated |
| VarenPoser, new folder with intrinsics | https://drive.google.com/drive/folders/1P6ZKnnl2FXhkeCkMQUyRE3MdF2DuBxFA (from the CEFFYL README) | not stated (VAREN/PFERD terms) | not stated | synthetic VAREN horses | 21, names still undocumented (4DEquine repo commit 746c1f4 and CVPR supplement checked) | none | Drive folder (manual) | Same as before. Not converted |

Checked and **not useful / not public**: Giannone et al. 2026 (PMC13126938): 1 horse, 8 keypoints (muzzle, head, withers, tail, 4 limb
points), no data statement. "Monitoring Horses in Stalls" (arXiv 2510.17409): custom data, not released. Se-SlowFast
(preprints 202409.0016, same group as Sensors 2024): 48 horses, ODHS/STHPB, "on request". Arora et al. Sensors 2026 (26/7/2202)
covers horse–human interaction, not stalls, and its data statement was not read (page truncated). MOUNT-Cattle (2603.16596)
and cow_plos (PLOS One) are cattle. The cattle-lameness set (2504.16404) is cattle and not released. WildlifeReID-10k has zebras, no horses.
Mendeley "Automatic Pain Assessment in Horses" (t8rtzcgwxm): the page content could not be read (not verified).
Mendeley 8xy2ck2cwv: the page could not be summarised (not verified).

### 2.2 Status of the already listed sources (2026-12-15)

| Source | Status today | Notes |
|---|---|---|
| Horse-30 (HF mwmathis/Horse-30) | alive; sha256 `562c172a…e068` matches the project copy | archive contains two licence files: `license.txt` = CC BY-NC 4.0, `license-CCBY-NC-SA4.0.txt`; HF card CC BY-NC-SA 4.0 |
| APTv2 (HF DenisKochetov/APTv2) | alive; annotations sha `504bb3b8…7996` matches; images `APTv2.zip` 27.59 GB sha `7303c86d…24df6` | also `ap10k_aptv2_felidae.zip` (not needed) |
| AP-10K YOLO (HF LibreYOLO) | alive, sha `8060c9a9…ac8a79`, lastModified 2026-07-06 | CC BY 4.0 tag |
| Mu 2020 (HF JitengMu) | alive; horse zip sha `f60e0454…80a1` matches | MIT tag |
| KABR (HF imageomics) | alive, CC0-1.0, lastModified 2026-01-07 | |
| Animal-Pose MMPose annotations | `download.openmmlab.com/…/animalpose_annotations.tar` HTTP 200 | |
| AwA-Pose, DLC_Horse, PFERD code, APTv2 code, AP-10K, CattleEyeView, MammAlps, Animal-in-Motion (GitHub) | all repos alive (git ls-remote) | |
| Zenodo records (HAF 14541977, SuperAnimal 14016777, MammAlps 15040901, CattleBehaviours6 23064957) | not re-verified: Zenodo answered 403 "unusual traffic" to the container | IRT record 4085075 was read through WebFetch |
| Roboflow, Mendeley, Dataverse, github.io | blocked or Cloudflare in the container | listed in the script's `list` output |

---

## 3. Conversion (D1)

### 3.1 Format and common rules

Output per source (inside the tar.gz) has `labels/<split>/<id>.txt`: YOLO-pose, class 0, 71 numbers per line, 6 decimals.
There is one `masks/<split>/<id>.txt` line per instance (22 ints, 1 = the source schema defines the point).
`truth_ext/<id>.json` holds the source names and raw `xyv`, mapped px keypoints, `schema_mask`, per-point `quality`
(exact/approx/check/none), `bbox_source`, horse/video/track ids, licence and the maps sha256. The rest is `manifest.csv`, `data.yaml` (`kpt_shape [22,3]`,
`flip_idx [1,0,2,3,4,8,9,10,5,6,7,14,15,16,11,12,13,18,17,19,20,21]`, `oks_sigmas_file` owned by E1, `schema_mask_dir`)
and `provenance/provenance.json` (code sha256 per file, keypoint_maps.json sha256 `848a473a…61c1`, source archive sha256).

- Absent from the source schema → `0 0 0`, mask 0. In the schema but not labelled → `0 0 0`, mask 1. Labelled but outside the
  image → v=0, mask 1 (counted as `oob`). v=1 only where the source has an occlusion flag (APTv2/AP-10K COCO v=1, Mu 2020
  vertex depth test). Sources without a flag (Animal-Pose, Horse-30, AwA) give v=2 for every labelled point.
- Instances with a box but no mapped visible point are **kept as box-only** (dropping them would leave unlabelled horses in
  the image). Instances without a usable box (Horse-30 frames with < 2 labelled points) are skipped. **D3 must then drop
  these images** (listed below), not keep them with a missing horse.
- Maps come from `datasets/keypoint_maps.json` (unchanged). `maps_extra.json` adds `awa_pose39` (new) and
  `horse30_nearright` (correction) and never overrides an original entry.
- Round trip NOCTALO → COCO (`to_coco.py`) → NOCTALO is identical on all fixtures (pytest). The COCO json carries
  `schema_mask` per annotation and `flip_idx` in the category.
- **YOLO-pose gotcha (plan §2):** v=0 alone would teach "ears invisible" on AP-10K-like data. Training must read `masks/`
  (patched loss or per-keypoint weights). E1 owns that.

### 3.2 Per-source counts

| Source | Scheme | Images | Horse instances | txt written | Points in schema / inst | Visible / inst | Split hint | README / reference count |
|---|---|---|---|---|---|---|---|---|
| APTv2 (horse, cat 3) | ap10k (13 used) | 1,430 | 3,518 (296 box-only) | 1,430 | 14 | 10.9 | train 999 / val 178 / test 253 images; 140 tracks, 97 videos | train 2,564 + val 340 + test 614 = 3,518 ✓. The README's 6,757 includes 3,239 zebras (`--categories 3,12`) |
| Animal-Pose (horse, cat 4) | animal_pose (17) | 723 | 960 (1 box-only) | 200 (self-collected) | 17 | 11.3 | all | 960 / 723 ✓. 523 VOC images: truth_ext only until VOC2012 is on the Mac |
| AwA-Pose horse | awa_pose39 (17, proposal) | 317 | 335 | 0 | 17 | 10.8 | all | 317 pickles; 18 contain a second animal (`a2`) → 335 |
| Horse-30 | horse30_nearright (13) | 7,896 | 7,896 | 7,896 | 13 | 10.1 | all; horse_id = video folder (30) | 8,114 frames: 27 with no point (matches the Ceballos audit's 27) + 191 with one point = 218 skipped |
| Mu 2020 synthetic | mu2020_tigdog18 (15) | 10,000 | 10,000 | 10,000 | 15 | 14.8 (9.8 v=2) | all; video_id = animation (7) | 10,000 ✓ |
| AP-10K YOLO | ap10k (13) | — | — | — | — | — | — | data only on the Mac; converter tested on a fixture (horse = class 20 looked up in the yaml) |
| VarenPoser sample | — | — | — | — | — | — | — | skipped: keypoint names still undocumented |
| PFERD | — | — | — | — | — | — | — | out of D1 scope; used for D2 reference ratios only (no data written) |

Source-specific decisions:
- **APTv2:** the 17-point COCO semantics are kept. 11 points were outside the 1920×1080 frame → v=0. `folder_species` is kept: **90 category-3
  boxes are in non-horse videos** (wolf, cheetah, deer, cat folders); flagged `category_matches_folder=false`. Check them on
  the Mac before training, or drop them. horse_id = `<video>_t<track>`, split by video.
- **Animal-Pose:** bbox is `[x0,y0,x1,y1]` (tightness test: the maximum keypoint x is a median 9.6 % inside x1; read as xywh, 150/200
  boxes would leave the image). No horse/video id: split risk (same horse in several VOC images) is unknown.
- **AwA-Pose:** pickles read with a no-class `Unpickler`. Map (proposal): eyes, nose, `*_earend`→ears, tail_base,
  `tail_end`→tail_tip (check), front knee→carpus, front paw→front hoof, `back_*_thai`→stifle (check), back knee→hock,
  back paw→hind hoof. Not mapped: `front_*_thai` (= elbow, see §4), `neck_base/neck_end/back_*` (poll/withers/croup
  candidates, positions not verifiable without images). **The first real-image `tail_tip` candidate** (tail_end is 2.27×
  hock→hoof long, i.e. the end of the hair).
- **Horse-30:** per-video CSVs, bbox = all labelled source points incl. Hip/Ischium/fetlocks + 10 %. The corrected map
  gives r_eye, r_shoulder, r_carpus/hoof (Near*), l_carpus/hoof (Off*), r_stifle, r_hock/hoof (Near*), l_hock/hoof (Off*), withers.
  Do not train on all three Horse-10 splits together (HF card).
- **Mu 2020:** keypoints = vertices `vertex_idx` of `kpts.npy` (3299×3, column 2 = depth-test visibility: 1→v2, 0→v1).
  1,901 points fell outside the 640×480 frame → v=0. bbox from `_seg.png`. Nose = chin (approx). Filenames: 5,000 `ori_` +
  5,000 texture-randomised; they are different frames (checked 3 pairs), so this is not a duplicate risk.

---

## 4. Validation (D2)

Reference: no NOCTALO synthetic truth was available in the container (`k2/truth_sample` absent). Bone ratios are compared
with **PFERD 3D marker ratios** (`pferd_reference.json`: horses ID 1, 3, 5, 13 trials, every 24th frame). PFERD markers sit
on the skin and give 3D lengths, so the reference is not ground truth. The quoted NOCTALO v0.10s value is used where known (front 1.90).
`validate_external.py --noctalo-labels <dir>` adds the NOCTALO distribution on the Mac. Flag threshold 25 %
[ENGINEERING ESTIMATE].

PFERD reference medians: shoulder→carpus / carpus→hoof **1.73** (per horse 1.68 / 1.86 / 1.67); elbow→carpus / carpus→hoof
**1.07**; stifle→hock / hock→hoof **0.85**; withers→tail_base / carpus→hoof **3.59**; shoulder→front hoof / stifle→hind hoof
**1.25**; temple→nostril / temple→ear top 1.87 (one horse; temples sit behind the eyes, so this ratio is biased high).

### 4.1 Bone ratios (2D, median [p25–p75], n segments; difference vs PFERD)

| Source | front shoulder-carpus / carpus-hoof | hind stifle-hock / hock-hoof | eye-nose / eye-ear | withers-tail / carpus-hoof | shoulder-hoof / stifle-hoof |
|---|---|---|---|---|---|
| APTv2 (as converted) | (shoulder dropped) | 0.85 [0.72–1.02] 4,972, −0 % | — | — | — |
| APTv2 raw (neck/shoulder kept, check only) | **0.95**, n 5,360, **−45 % FLAG** | 0.85 | — | — | **0.92, −27 % FLAG** |
| Animal-Pose | — (no shoulder) | 0.87 [0.62–1.07] 775, +2 % | 1.62 [1.41–1.88] 1,169, −13 % | 2.78 [2.24–3.46] 779, −22 % | — |
| AwA-Pose | — | 0.78 [0.64–0.93] 304, −9 % | **1.17 [1.07–1.27] 476, −37 % FLAG** | — | — |
| Horse-30 | 1.34 [1.22–1.53] 5,373, −22 % | 0.85 [0.73–1.14] 5,020, +0 % | — | — | 1.07, −14 % |
| Mu 2020 | 1.96 [1.76–2.19] 19,848, +13 % (NOCTALO quoted 1.90) | 0.88 [0.75–1.03] 19,961, +4 % | — | — | 1.18, −6 % |

Landmarks with > 25 % deviation and the decision:
- AP-10K/APTv2 `shoulder` (5, 8): ratio 0.95 = elbow (PFERD elbow 1.07). **Keep dropped.** AP-10K `neck` (3) at 0.61 along
  eye→shoulder: **keep dropped.**
- AwA-Pose eye→nose / eye→ear 1.17 vs Animal-Pose 1.62 (both real photos, so it is not just the PFERD temple bias): either AwA
  `nose` sits higher on the face or `earend` is further out. **Set nose and ears to quality "check" and verify on AwA2 images on the Mac**;
  until then use AwA with those points masked.
- AwA `front_*_thai`→knee / knee→paw = 0.99 (elbow-like) → not mapped to the shoulder (done).
- Not flagged but noted: Horse-30 `Shoulder` −22 % (point of shoulder rather than the joint; `Foot` is ground contact) →
  quality approx. Animal-Pose withers→tail / carpus→hoof −22 %: the source tail base may sit further forward, or the views are
  foreshortened; not flagged.

### 4.2 Left/right tests

| Source | Facing + single-eye test (consistent / inconsistent) | Eye vs limb visibility (sources with an occlusion flag) | Verdict on L/R |
|---|---|---|---|
| APTv2 | 547 / 10 (1.8 %) | 231 / 27 (10 %) | OK; flagged instances in `d2_report` worst list |
| Animal-Pose | 387 / 17 (4.2 %) | n/a | OK |
| AwA-Pose | 112 / 3 | n/a | OK |
| Horse-30, old map (near = left) | **0 / 5,108** | n/a | **swapped** |
| Horse-30, corrected map | 5,108 / 0 | n/a | OK |
| Mu 2020 | 5,375 / 156 (2.8 %) | 5,315 / 85 | OK, L/R verified |

The residual 2–4 % includes real cases (head turned, three-quarter views), so it is not all label error.

### 4.3 Format and sanity checks (all labels/*.txt and truth_ext)

| Check | APTv2 | Animal-Pose | AwA | Horse-30 | Mu 2020 |
|---|---|---|---|---|---|
| lines with ≠ 71 numbers, coords ∉ [0,1], bad v, v=0 with coords, v>0 at (0,0), mask line mismatch, mask0 & v>0 | 0 | 0 | (no txt) | 0 | 0 |
| duplicated visible coordinates (instances) | 101 | 3 | 0 | 0 | 0 |
| keypoints > 5 % outside the source bbox | 201 | 56 | 0 | 0 | 0 |
| box-only instances | 296 | 1 | 0 | 0 | 0 |

APTv2 duplicates and outside-box points are source annotation noise (Horse-30/Mu boxes are built from the points or the mask, so
they cannot fail this check).

### 4.4 Cross-source agreement
No shared images among the available sources (AP-10K is not in the container; APTv2 and AP-10K overlap only on the Mac).
The distributions agree on the hind ratio (0.78–0.88 everywhere vs PFERD 0.85). AwA and Animal-Pose disagree on the head ratio (above).
`validate_external.py` can be re-run on the Mac with AP-10K + APTv2 for the image-level comparison.

### 4.5 Overlay sheets
`d2/qa_horse30.jpg`, `qa_mu2020.jpg`, `qa_animal_pose.jpg` (0.8–0.9 MB each; red = left, blue = right, yellow =
midline; filled = v2, ring = v1; NOCTALO index + short name at each point; R = random, W = worst). Horse-30 shows the
camera-side legs in blue (right). The Mu worst list is dominated by the `death` (lying) animation, where 2D bone ratios
are meaningless. This is expected and is not a label error. APTv2 and AwA sheets need images (Mac):
`--sheet aptv2=data/external/aptv2/APTv2/data --sheet awa_pose=<AwA2>/JPEGImages/horse`.

### 4.6 Verdicts

| Source | Verdict | Conditions |
|---|---|---|
| APTv2 horse | **use with mask** | masks from `masks/`; drop or check the 90 folder-mismatch boxes; split by video |
| AP-10K (Mac) | **use with mask** | same map as APTv2 (3, 5, 8 dropped) |
| Animal-Pose horse | **use with mask** | best real schema (17 points incl. withers, ears); write VOC txt on the Mac |
| Horse-30 | **use with mask, with the corrected map only** | `horse30_nearright`; never the old `horse30` map; drop the 218 skipped frames; split by horse folder; hooves approx |
| Mu 2020 | **use with mask** (synthetic baseline / pretraining) | nose = chin (approx); lying (`death`) frames fine for pose, not for bone checks |
| AwA-Pose horse | **use with mask after Mac overlay** | nose/ears/tail_tip/stifle "check" until seen on AwA2 images; tiny (335) |
| VarenPoser | **do not use (yet)** | keypoint names undocumented |
| AP-10K/APTv2 neck + shoulders | **do not use** | different landmarks (§4.1) |

---

## 5. Mac download (Part 3)

`bash research/d1/fetch_external_v2.sh small|large|all|list` from the repo root. It writes into `data/external/<name>/` using the same
folder names as tonight's session (ap10k_yolo, horse30, aptv2, animal_pose, voc2012, haf2024, dlc_horse_gait, awa_pose,
mu2020_synthetic_horse) plus new ones (showground_horse, showground_horse_meta, megakpt, hoofed_animals, horse_donkey_irt,
mammalps, superanimal_q80k, kabr). It skips files whose sha256 matches (or that carry a `.done` marker or the expected size), resumes
partial files with `curl -L -C -`, unpacks once (it skips folders that someone else already unpacked) and prints a summary
and the manual list (Roboflow, Mendeley, Drive folders). `small` ≈ 8 GB (mostly AP-10K, VOC2012, DLC_Horse, Horse-30);
`large` adds APTv2 images 27.6 GB, Mu 2020 4.4 GB, Showground 3.6 GB, MegaKPT 4.7 GB, SuperAnimal ~46 GB, AwA2 ~13 GB and KABR ~60 GB.
Tested here: syntax, download, and skip on a re-run (small HF files). Large downloads were not run.

## 6. What is left for the Mac (D3)
1. Run `fetch_external_v2.sh small` (+ `large` for APTv2 images and Showground if wanted).
2. Re-run the converters against `data/external/` (AP-10K for the first time; Animal-Pose with `--images-dir VOC2012/JPEGImages`
   to write the 523 missing txt; AwA with `--images-dir`).
3. Run `validate_external.py` with images for APTv2/AP-10K/AwA sheets and with `--noctalo-labels` (v11m or v12 labels) for the
   NOCTALO bone-ratio reference. Check the 90 APTv2 folder-mismatch boxes and AwA nose/ears/tail_end.
4. Copy images into `images/<split>/<id>.jpg` next to the labels (ids in the manifests), re-split by horse/video.

## 7. Not verified
- Zenodo record metadata for HAF, SuperAnimal, MammAlps, CattleBehaviours6 (Zenodo 403 to the container).
- The direct file URLs of the IRT record (`…/files/hdthermal_dataset.zip?download=1`, built from the page's file name) and
  AwA2 (`AwA2-data.zip`).
- The Showground annotation licence ("to be decided" in the release README).
- Whether MegaKPT contains horses, and what its "cleaning" changed.
- PFERD reference: 3 horses, skin markers, 3D lengths vs 2D image ratios. The 25 % threshold is an engineering estimate.

Decision needed: accept the Horse-30 near_side = right correction in `keypoint_maps.json` (§1.1).
Decision needed: drop or keep the 90 APTv2 category-3 boxes found in non-horse videos.
Decision needed: add `awa_pose39` to `keypoint_maps.json` after the Mac overlay check, and whether to use AwA `tail_end` as `tail_tip`.
