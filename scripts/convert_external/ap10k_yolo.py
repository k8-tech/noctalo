"""AP-10K YOLO-pose re-pack (HF LibreYOLO/ap10k-pose) -> NOCTALO-22.

Layout: <root>/labels/{train,val}/<name>.txt, <root>/images/{train,val}/<name>.jpg, <root>/ap10k-pose.yaml.
Line: <cls> cx cy w h + 17 x (x y v), normalised. Horse class is looked up by name in the yaml (`horse`),
default 20 (zebra 21). v: 0 not labelled, 1 labelled occluded, 2 visible (COCO semantics carried over).
If the image is missing the converter works in normalised space (img_w = img_h = 1, flag `coords_normalised`).
AP-10K neck (3) and shoulders (5, 8) are dropped by the map (different landmarks on horses).
"""
import argparse
import re
from pathlib import Path

from .common import ImageRec, Instance, LICENCES, Writer, load_maps, sha256_file


def class_ids(root, names=("horse",)):
    y = Path(root) / "ap10k-pose.yaml"
    ids = {}
    if y.exists():
        txt = y.read_text()
        for m in re.finditer(r"^\s*(\d+)\s*:\s*['\"]?([A-Za-z _-]+?)['\"]?\s*$", txt, re.M):
            ids[m.group(2).strip()] = int(m.group(1))
    return {n: ids.get(n, {"horse": 20, "zebra": 21}.get(n)) for n in names}


def image_size(p):
    try:
        from PIL import Image
        with Image.open(p) as im:
            return im.size
    except Exception:
        return None


def load(root, names=("horse",)):
    root = Path(root)
    cid = class_ids(root, names)
    inv = {v: k for k, v in cid.items()}
    recs = []
    for split_dir in sorted((root / "labels").glob("*")):
        split = split_dir.name
        for lf in sorted(split_dir.glob("*.txt")):
            insts = []
            lines = [l.split() for l in lf.read_text().splitlines() if l.strip()]
            lines = [l for l in lines if int(l[0]) in inv]
            if not lines:
                continue
            img = next((p for p in [root / "images" / split / (lf.stem + e) for e in (".jpg", ".png", ".jpeg")]
                        if p.exists()), None)
            size = image_size(img) if img else None
            W, H = size if size else (1, 1)
            for l in lines:
                v = [float(x) for x in l[1:]]
                cx, cy, bw, bh = v[:4]
                kp = v[4:]
                src = []
                for i in range(len(kp) // 3):
                    x, y, vis = kp[3 * i] * W, kp[3 * i + 1] * H, int(kp[3 * i + 2])
                    if kp[3 * i] == 0 and kp[3 * i + 1] == 0:
                        vis = 0
                    src.append((x, y, vis))
                insts.append(Instance(src_kpts=src, bbox=[(cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H],
                                      cls_name=inv[int(l[0])]))
            rid = f"ap10k_{lf.stem}"
            recs.append(ImageRec(id=rid, source="ap10k", source_image=f"images/{split}/{img.name if img else lf.stem}",
                                 img_w=W, img_h=H, split_hint=split, horse_id=None, video_id=None, instances=insts,
                                 extra={"coords_normalised": size is None}))
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="unzipped ap10k-pose/ folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-zebra", action="store_true")
    ap.add_argument("--maps", default=None)
    ap.add_argument("--archive", default=None)
    a = ap.parse_args(argv)
    maps = load_maps(a.maps)
    names = ("horse", "zebra") if a.with_zebra else ("horse",)
    w = Writer(a.out, "ap10k", "ap10k", maps, LICENCES["ap10k"]).convert(load(a.root, names))
    arch = {a.archive: sha256_file(a.archive)} if a.archive else {}
    return w.finish(arch, {"classes": names})


if __name__ == "__main__":
    print(main())
