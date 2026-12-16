"""Animal-Pose (Cao et al. 2019) keypoints.json -> NOCTALO-22 (horse = category 4).

Source visibility: 0 = not labelled, 1 = labelled. No occluded flag -> labelled = v=2 (documented assumption).
bbox in keypoints.json is [x0, y0, x1, y1] (tightness test in D1: median kp x_max 9.6 % inside x1; read as
x,y,w,h 150/200 self-collected boxes would leave the image). Converted to x,y,w,h.
Image size: read from --images-dir (self-collected ho*.jpeg; VOC JPEGImages on the Mac). Without the image the
record gets truth_ext only (txt pending, D3 writes it once VOC2012 is there).
"""
import argparse
import json
from pathlib import Path

from .common import ImageRec, Instance, LICENCES, Writer, load_maps, sha256_file


def find_image(dirs, name):
    for d in dirs:
        for p in (Path(d) / name, Path(d) / "horse" / name):
            if p.exists():
                return p
    return None


def load(kp_json, image_dirs=(), category=4):
    from PIL import Image
    d = json.loads(Path(kp_json).read_text())
    by = {}
    for i, a in enumerate(d["annotations"]):
        if a["category_id"] == category:
            by.setdefault(a["image_id"], []).append((i, a))
    recs = []
    for iid, anns in by.items():
        name = d["images"][str(iid)]
        p = find_image(image_dirs, name)
        W = H = None
        if p is not None:
            with Image.open(p) as im:
                W, H = im.size
        insts = []
        for i, a in anns:
            x0, y0, x1, y1 = a["bbox"]
            src = [(x, y, 2 if v > 0 else 0) for x, y, v in a["keypoints"]]
            insts.append(Instance(src_kpts=src, bbox=[x0, y0, x1 - x0, y1 - y0], bbox_source="source(xyxy)",
                                  source_ann_id=i))
        origin = "self_collected" if name.startswith("ho") else "voc2012"
        rid = f"animalpose_{Path(name).stem}"
        recs.append(ImageRec(id=rid, source="animal_pose", source_image=name, img_w=W, img_h=H, split_hint="all",
                             horse_id=None, video_id=None, instances=insts, extra={"origin": origin}))
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keypoints-json", required=True)
    ap.add_argument("--images-dir", action="append", default=[],
                    help="dir(s) with images (animalpose_image_part2, VOC2012/JPEGImages); repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default=None)
    a = ap.parse_args(argv)
    maps = load_maps(a.maps)
    w = Writer(a.out, "animal_pose", "animal_pose", maps, LICENCES["animal_pose"]).convert(
        load(a.keypoints_json, a.images_dir))
    return w.finish({a.keypoints_json: sha256_file(a.keypoints_json)},
                    {"visibility": "labelled -> 2 (no occlusion flag)", "bbox": "xyxy in source"})


if __name__ == "__main__":
    print(main())
