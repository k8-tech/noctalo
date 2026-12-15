"""Write data/external/INDEX.md from the table below plus live sizes / checks.
Usage: python -I scripts/tools/external_index.py data/external [status.json]
status.json (optional): {"folder": {"sha": "...", "status": "..."}} overrides."""
import json, os, subprocess, sys, datetime

E = sys.argv[1]
OVR = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
T = [  # folder, dataset, licence, source, contents (horse part), sha, status
 ("ap10k_yolo", "AP-10K (YOLO-pose re-pack, split 1)", "CC BY 4.0 (MMPose docs say non-commercial)",
  "https://huggingface.co/datasets/LibreYOLO/ap10k-pose", "8,018 images (7,023 train / 995 val), 54 species, 17 kp YOLO txt; horse = class 20: 160 label files (140 train / 20 val). `unpacked/ap10k-pose/ap10k-pose.yaml`",
  "ok (8060c9a9…)", "complete, unpacked"),
 ("dlc_horse_gait", "DLC_Horse (Niknejad) stereo walk videos", "no licence (default copyright, private research only)",
  "https://github.com/NarimanNiknejad/DLC_Horse", "169 walk .avi + 169 DLC predictions (.h5) + labelled mp4; side view on a track, not a stall", "n/a (git clone)", "complete"),
 ("haf2024", "HAF 2024 horse face pain / no pain crops", "CC BY 4.0", "https://zenodo.org/records/14541977",
  "605 face crops (png) in `unpacked/Pain and NoPain/`", "ok (80cc331f…)", "complete, unpacked"),
 ("voc2012", "PASCAL VOC 2012 trainval (images for Animal-Pose)", "VOC terms / Flickr image rights",
  "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar", "17,125 JPEGs in `unpacked/VOCdevkit/VOC2012/JPEGImages`; Animal-Pose horse images 2007_*/2008_* come from here",
  "no published sha (computed e14f7632…)", "complete, unpacked"),
 ("horse30", "Horse-30 / Horse-10 (Mathis et al. 2021)", "CC BY-NC-SA 4.0", "https://huggingface.co/datasets/mwmathis/Horse-30",
  "8,114 labelled frames, 30 horses (+2 extra folders), 22 kp, near side only. Near side = horse's RIGHT (frames face right) - mapping corrected in configs/keypoint_maps_external.json. Labels: `unpacked/horse10/labeled-data/<horse>/CollectedData_Byron.csv/.h5`",
  "ok (562c172a…)", "complete, unpacked"),
 ("mu2020_synthetic_horse", "Mu et al. CVPR 2020 synthetic horses", "MIT (HF card); code GPL-3.0; CAD/animation from a commercial pack",
  "https://huggingface.co/datasets/JitengMu/CVPR2020_Learning_from_Synthetic_Animals_release", "`horse_combineds5r5_texture.zip` 4.4 GB: 10k synthetic horse frames + kp, masks, part seg (`unpacked/`); `seleted_imgs.zip`: 1,663 example images",
  "ok (f60e0454…, 92dc070f…)", "complete, unpacked (first attempt was cut at 0.9 GB; resumed and verified)"),
 ("aptv2_annotations", "APTv2 annotations (video animal pose tracking)", "Apache-2.0 (frames from YouTube: image rights not granted)",
  "https://huggingface.co/datasets/DenisKochetov/APTv2", "COCO-style JSONs, 30 species, 17 kp. Horse: train 2,564 inst / 999 imgs, val 340 / 178, test 614 / 253. `unpacked/APTv2/annotations/`",
  "ok (504bb3b8…)", "complete, unpacked"),
 ("aptv2", "APTv2 images (large set)", "as above", "https://huggingface.co/datasets/DenisKochetov/APTv2 (APTv2.zip)",
  "all video frames for the annotations above (27.6 GB zip)", "no published sha", "downloading"),
 ("animal_pose", "Animal-Pose (Cao et al. 2019)", "not stated; images are VOC / self-collected",
  "https://sites.google.com/view/animal-pose/", "`keypoints.json` (20 kp, horse 960 instances) + self-collected images (`unpacked/animalpose_image_part2/`); VOC images in ../voc2012",
  "ok (9c80a130…, 7843602…)", "complete, unpacked"),
 ("awa_pose", "AwA-Pose (Banik et al.)", "MIT (annotations)", "https://github.com/prinik/AwA-Pose",
  "repo with annotations for 35 classes; horse: 317 pickles in `AwA-Pose_repo/Annotations/horse/`. Images are in AwA2 (13 GB, not downloaded)", "n/a (git clone)", "annotations only"),
 ("pferd", "PFERD mocap (Li et al., Sci Data 2024)", "non-commercial research, no redistribution (TERMS.txt)",
  "https://doi.org/10.7910/DVN/2EXONE", "C3D / FBX / hSMAL / CAM for horses ID_1..ID_5 + full DEMO/ID_1 trial (2D kp, seg videos). No RGB video (332 GB). Per-file md5 in `md5_check.txt`",
  "md5 per file", "downloading"),
 ("varenposer_sample", "VarenPoser / 4DEquine, 1 shard", "code BSL-1.1; data not stated (VAREN terms, non-commercial)",
  "https://github.com/luoxue-star/4DEquine", "1 of 1,171 shards: 1,201 files (frames + params) in `unpacked/`", "ok (60299715…)", "sample only"),
 ("superanimal_q80k", "SuperAnimal-Quadruped-80K (large set)", "no single licence: inherits the source sets (AwA-Pose, Animal-Pose, Horse-30, iNaturalist CC BY-NC ...); treat as non-commercial",
  "https://zenodo.org/records/14016777", "about 80k images (name says 80K), 39-kp SuperAnimal quadruped scheme (45.9 GB tar.gz)", "Zenodo md5 6df48c09… (check pending)", "queued after APTv2 images"),
]
def size(p):
    try: return subprocess.run(["du", "-sh", p], capture_output=True, text=True).stdout.split("\t")[0]
    except Exception: return "?"
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
L = [f"# External datasets on this Mac (updated {now})", "",
     f"Root: `{os.path.abspath(E)}` (gitignored). Per-dataset notes with licence details: `_sources/<name>.md`; "
     "keypoint maps to NOCTALO-22: `configs/keypoint_maps_external.json`, `docs/keypoint_mapping_external.md`.",
     "Everything here is for private, non-commercial thesis research. Do not redistribute PFERD, Horse-30, VarenPoser or AwA images.", "",
     "| Dataset | Folder | Size | Checksum | Licence | Source | What is inside (horse) | Status |", "|---|---|---|---|---|---|---|---|"]
for f, ds, lic, url, what, sha, st in T:
    o = OVR.get(f, {}); sha = o.get("sha", sha); st = o.get("status", st)
    sz = size(os.path.join(E, f)) if os.path.isdir(os.path.join(E, f)) else "-"
    L.append(f"| {ds} | `{f}/` | {sz} | {sha} | {lic} | {url} | {what} | {st} |")
L += ["", "Free disk after downloads: " + subprocess.run(["df", "-h", E], capture_output=True, text=True).stdout.splitlines()[-1].split()[3]]
open(os.path.join(E, "INDEX.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L[-3:]))
