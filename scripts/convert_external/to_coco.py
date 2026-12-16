"""NOCTALO-22 label folder -> COCO keypoints json (for MMPose / DeepLabCut), and back (round-trip test).

Reads <dir>/labels/<split>/<id>.txt (+ masks/<split>/<id>.txt, truth_ext/<id>.json for image size, source ids).
COCO keypoints: 22 x (x, y, v) in px; v copied (0/1/2). Extra per-annotation fields: schema_mask, noctalo_id,
source. Category 1 'horse' with NOCTALO-22 names and the spec skeleton (1-based, COCO convention).
from_coco() writes the txt + mask lines back; NOCTALO -> COCO -> NOCTALO must be identical (pytest).
"""
import argparse
import json
from pathlib import Path

from .common import FLIP_IDX, K, NOCTALO22, SKELETON, parse_yolo_line


def _fmt(v):
    return f"{min(max(v, 0.0), 1.0):.6f}"


def to_coco(label_dir, split=None):
    label_dir = Path(label_dir)
    images, anns = [], []
    splits = [split] if split else sorted(p.name for p in (label_dir / "labels").glob("*") if p.is_dir())
    aid = 0
    for s in splits:
        for i, lf in enumerate(sorted((label_dir / "labels" / s).glob("*.txt"))):
            rid = lf.stem
            meta = json.loads((label_dir / "truth_ext" / f"{rid}.json").read_text())
            W, H = meta["img_w"], meta["img_h"]
            mf = label_dir / "masks" / s / f"{rid}.txt"
            masks = [list(map(int, l.split())) for l in mf.read_text().splitlines() if l.strip()] if mf.exists() else None
            img_id = len(images) + 1
            images.append({"id": img_id, "file_name": f"images/{s}/{rid}.jpg", "width": W, "height": H,
                           "noctalo_id": rid, "split": s, "source": meta["source"],
                           "horse_id": meta.get("horse_id"), "video_id": meta.get("video_id")})
            for j, line in enumerate(l for l in lf.read_text().splitlines() if l.strip()):
                cls, (cx, cy, bw, bh), kp = parse_yolo_line(line)
                flat = []
                for x, y, v in kp:
                    flat += [x * W, y * H, v]
                aid += 1
                anns.append({"id": aid, "image_id": img_id, "category_id": cls + 1, "iscrowd": 0,
                             "bbox": [(cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H], "area": bw * W * bh * H,
                             "keypoints": flat, "num_keypoints": sum(1 for p in kp if p[2] > 0),
                             "schema_mask": masks[j] if masks else [1] * K})
    cats = [{"id": 1, "name": "horse", "supercategory": "animal", "keypoints": NOCTALO22,
             "skeleton": [[a + 1, b + 1] for a, b in SKELETON], "flip_idx": FLIP_IDX}]
    return {"info": {"description": "NOCTALO-22 external labels (convert_external.to_coco)"},
            "images": images, "annotations": anns, "categories": cats}


def from_coco(coco):
    """Return {noctalo_id: (split, [txt lines], [mask lines])}."""
    out = {}
    by = {}
    for a in coco["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        W, H = im["width"], im["height"]
        lines, masks = [], []
        for a in sorted(by.get(im["id"], []), key=lambda a: a["id"]):
            x, y, w, h = a["bbox"]
            vals = [str(a["category_id"] - 1)] + [_fmt(v) for v in ((x + w / 2) / W, (y + h / 2) / H, w / W, h / H)]
            k = a["keypoints"]
            for i in range(K):
                px, py, v = k[3 * i], k[3 * i + 1], int(k[3 * i + 2])
                vals += [_fmt(px / W), _fmt(py / H), str(v)] if v > 0 else ["0.000000", "0.000000", "0"]
            lines.append(" ".join(vals))
            masks.append(" ".join(map(str, a.get("schema_mask", [1] * K))))
        out[im["noctalo_id"]] = (im["split"], lines, masks)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label-dir", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", required=True, help="output json path")
    a = ap.parse_args(argv)
    coco = to_coco(a.label_dir, a.split)
    Path(a.out).write_text(json.dumps(coco))
    return {"images": len(coco["images"]), "annotations": len(coco["annotations"])}


if __name__ == "__main__":
    print(main())
