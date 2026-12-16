"""APTv2 (and any AP-10K-style COCO json) -> NOCTALO-22.

COCO visibility: 0 = not labelled -> v=0 (schema_mask stays 1), 1 = labelled not visible -> v=1, 2 -> v=2.
APTv2 horse = category 3, zebra = 12 (zebra only with --categories 3,12; class name kept in truth_ext).
Ids: aptv2_<image_id>; horse_id = <video_id>_t<track_id>; split hint = the json split (train/val/test).
The folder species from file_name is kept (`folder_species`): some category-3 boxes sit in non-horse videos.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from .common import ImageRec, Instance, LICENCES, Writer, load_maps, sha256_file

CAT_NAMES = {3: "horse", 12: "zebra"}


def load(ann_dir, categories=(3,), splits=("train", "val", "test"), prefix="aptv2"):
    ann_dir = Path(ann_dir)
    recs = {}
    for split in splits:
        f = ann_dir / f"{split}_annotations.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        ims = {i["id"]: i for i in d["images"]}
        by_img = defaultdict(list)
        for a in d["annotations"]:
            if a["category_id"] in categories:
                by_img[a["image_id"]].append(a)
        for iid, anns in by_img.items():
            im = ims[iid]
            parts = im["file_name"].split("/")
            folder_species = re.sub(r"^\d+", "", parts[1]) if len(parts) > 2 else None
            insts = []
            for a in sorted(anns, key=lambda a: a["id"]):
                k = a["keypoints"]
                src = [(k[3 * i], k[3 * i + 1], int(k[3 * i + 2])) for i in range(len(k) // 3)]
                insts.append(Instance(src_kpts=src, bbox=list(a["bbox"]), bbox_source="source",
                                      cls_name=CAT_NAMES.get(a["category_id"], str(a["category_id"])),
                                      track_id=a.get("track_id"), source_ann_id=a["id"],
                                      extra={"folder_species": folder_species,
                                             "category_matches_folder": folder_species in ("horse", "zebra")
                                             and CAT_NAMES.get(a["category_id"]) == folder_species}))
            vid = anns[0].get("video_id", im.get("video_id"))
            tracks = sorted({str(a.get("track_id")) for a in anns})
            rid = f"{prefix}_{iid:06d}"
            recs[rid] = ImageRec(id=rid, source=prefix, source_image=im["file_name"], img_w=im["width"],
                                 img_h=im["height"], split_hint=split, horse_id="|".join(f"{vid}_t{t}" for t in tracks),
                                 video_id=vid, instances=insts,
                                 extra={"difficulty": parts[0], "folder_species": folder_species})
    return list(recs.values())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ann-dir", required=True, help="APTv2/annotations (train/val/test_annotations.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", default="3", help="3 = horse, 12 = zebra (e.g. 3,12)")
    ap.add_argument("--maps", default=None)
    ap.add_argument("--archive", default=None, help="source archive for sha256 provenance")
    a = ap.parse_args(argv)
    maps = load_maps(a.maps)
    cats = tuple(int(c) for c in a.categories.split(","))
    w = Writer(a.out, "aptv2", "aptv2", maps, LICENCES["aptv2"]).convert(load(a.ann_dir, cats))
    arch = {a.archive: sha256_file(a.archive)} if a.archive else {}
    return w.finish(arch, {"categories": cats, "visibility": "COCO 0/1/2 kept"})


if __name__ == "__main__":
    print(main())
