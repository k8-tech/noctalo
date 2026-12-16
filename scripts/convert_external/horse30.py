"""Horse-30 / Horse-10 (DeepLabCut, CollectedData_Byron.csv) -> NOCTALO-22.

DLC has no visibility flag: a labelled point -> v=2, NaN -> v=0 (schema_mask=1).
Only the camera side is labelled. Default scheme `horse30_nearright` (maps_extra.json): near = horse's RIGHT
side, because every labelled frame faces right in the image and a right-facing horse shows its right side
(D2 L/R test; keypoint_maps.json `horse30` says left: use --scheme horse30 only to reproduce the old mapping).
Far-side points that Horse-30 does not define (l_eye, l_shoulder, l_stifle) get schema_mask=0 through the map.
Off-side limbs (Offknee, Offfrontfoot, Offhindhock, Offhindfoot) map to the left limb points.
No bbox in the source: bbox = all labelled source points (incl. Hip, Ischium, fetlocks) + 10 % margin.
horse_id = video folder (one horse per folder; two folders show two horses, only one is labelled).
"""
import argparse
import csv
import math
from pathlib import Path

from .common import ImageRec, Instance, LICENCES, Writer, load_maps, sha256_file


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    parts = rows[1][1:]
    coords = rows[2][1:]
    names = []
    for p, c in zip(parts, coords):
        if c == "x":
            names.append(p)
    out = []
    for r in rows[3:]:
        vals = r[1:]
        pts = []
        for i in range(len(names)):
            xs, ys = vals[2 * i], vals[2 * i + 1]
            x = float(xs) if xs not in ("", "nan", "NaN") else math.nan
            y = float(ys) if ys not in ("", "nan", "NaN") else math.nan
            pts.append((x, y))
        out.append((r[0], pts))
    return names, out


def image_size(p):
    from PIL import Image
    with Image.open(p) as im:
        return im.size


def load(root, maps, default_size=None, scheme="horse30_nearright"):
    """Uses the per-video CSVs (labeled-data/<video>/CollectedData_Byron.csv): their coordinates match the
    shipped PNGs (288x162, ChestnutHorseLight 576x324). The top-level CSV is the same labels x 1/0.3 (checked
    in D1: 780.0 vs 234.0 on Sample1/0001) and must not be used with these images."""
    root = Path(root)
    scheme_src = maps[scheme]["source"]
    near = maps[scheme].get("near_side", "left")
    recs = []
    for csvf in sorted((root / "labeled-data").glob("*/CollectedData_Byron.csv")):
        names, rows = read_csv(csvf)
        assert names == scheme_src, f"Horse-30 csv names differ from keypoint_maps.json: {names}"
        for rel, pts in rows:
            rel = rel.replace("labeled-data/", "")
            video, fname = rel.split("/")[-2], rel.split("/")[-1]
            img = root / "labeled-data" / video / fname
            size = image_size(img) if img.exists() else default_size
            W, H = size if size else (None, None)
            src = [(None, None, 0) if (math.isnan(x) or math.isnan(y)) else (x, y, 2) for x, y in pts]
            rid = f"horse30_{video}_{Path(fname).stem}"
            recs.append(ImageRec(id=rid, source="horse30", source_image=f"labeled-data/{video}/{fname}", img_w=W,
                                 img_h=H, split_hint="all", horse_id=video, video_id=video,
                                 instances=[Instance(src_kpts=src, bbox=None, bbox_source="keypoints+10%")],
                                 extra={"near_side": near}))
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="extracted horse10/ folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default=None)
    ap.add_argument("--archive", default=None)
    ap.add_argument("--scheme", default="horse30_nearright", choices=["horse30_nearright", "horse30", "horse30_nearleft_old"])
    a = ap.parse_args(argv)
    maps = load_maps(a.maps)
    w = Writer(a.out, "horse30", a.scheme, maps, LICENCES["horse30"]).convert(load(a.root, maps, scheme=a.scheme))
    arch = {a.archive: sha256_file(a.archive)} if a.archive else {}
    return w.finish(arch, {"visibility": "DLC: labelled -> 2, NaN -> 0", "near_side": maps[a.scheme].get("near_side", "left"),
                           "splits": "Horse-10 official splits are by horse; use horse_id (= folder)"})


if __name__ == "__main__":
    print(main())
