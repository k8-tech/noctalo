"""AwA-Pose horse annotations (pickles, Banik et al. 2021) -> NOCTALO-22 (map: maps_extra.json awa_pose39).

Each pickle = {'a1': {name: [x, y], ..., 'bbox': [x0, y0, x1, y1]}, 'a2': ...}. [-1, -1] = missing -> v=0.
No visibility flag -> labelled = v=2. Pickles are read with a restricted Unpickler (no classes allowed).
Images (AwA2 horse_*.jpg) are not in the container: without --images-dir only truth_ext is written.
"""
import argparse
import pickle
from pathlib import Path

from .common import ImageRec, Instance, LICENCES, Writer, load_maps


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked class {module}.{name}")


def safe_load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


def load(ann_dir, maps, images_dir=None):
    from PIL import Image
    names = maps["awa_pose39"]["source"]
    recs = []
    for f in sorted(Path(ann_dir).glob("*.pickle")):
        d = safe_load(f)
        W = H = None
        if images_dir:
            p = Path(images_dir) / (f.stem + ".jpg")
            if p.exists():
                with Image.open(p) as im:
                    W, H = im.size
        insts = []
        for key in sorted(d):
            a = d[key]
            unknown = set(a) - set(names) - {"bbox"}
            assert not unknown, f"{f.name}: unknown names {unknown}"
            src = []
            for n in names:
                x, y = a.get(n, [-1, -1])
                src.append((None, None, 0) if (x == -1 and y == -1) else (float(x), float(y), 2))
            x0, y0, x1, y1 = a["bbox"]
            insts.append(Instance(src_kpts=src, bbox=[x0, y0, x1 - x0, y1 - y0], bbox_source="source(xyxy)",
                                  source_ann_id=key))
        rid = f"awapose_{f.stem}"
        recs.append(ImageRec(id=rid, source="awa_pose", source_image=f.stem + ".jpg", img_w=W, img_h=H,
                             split_hint="all", horse_id=None, video_id=None, instances=insts))
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ann-dir", required=True)
    ap.add_argument("--images-dir", default=None, help="AwA2 JPEGImages/horse (Mac)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default=None)
    a = ap.parse_args(argv)
    maps = load_maps(a.maps)
    w = Writer(a.out, "awa_pose", "awa_pose39", maps, LICENCES["awa_pose"]).convert(load(a.ann_dir, maps, a.images_dir))
    return w.finish({}, {"visibility": "labelled -> 2", "bbox": "xyxy in source", "map": "maps_extra.json (proposal)"})


if __name__ == "__main__":
    print(main())
