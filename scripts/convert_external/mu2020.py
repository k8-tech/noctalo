"""Mu et al. 2020 synthetic horse (horse_combineds5r5_texture) -> NOCTALO-22.

Per frame: <stem>_kpts.npy = (3299, 3) per mesh vertex (x, y, vis) in px; the 18 TigDog points are the vertex
indices in keypoint_maps.json (mu2020_tigdog18.vertex_idx, same as the repo loader). vis 1 -> v=2, vis 0 -> v=1
(vertex hidden by depth test but in frame); outside the image -> v=0. bbox from <stem>_seg.png (255 = horse),
fallback all vertices. Frame size from the seg png (640x480). Index 7 (rump, unnamed) and chin-as-nose follow
the map (nose quality approx). horse_id = 'mu2020_mesh' (one model), video_id = animation name.
.npy is read with allow_pickle=False.
"""
import argparse
import re
from pathlib import Path

import numpy as np

from .common import ImageRec, Instance, LICENCES, Writer, load_maps, sha256_file

PAT = re.compile(r"^(ori_)?(\d+)_SK_horse_skeleton_horse_([A-Za-z]+)_anim_([\d.]+)_([\d.]+)_([\d.]+)_([\d.]+)\.png$")


def load(frames_dir, maps, limit=None):
    from PIL import Image
    idx = maps["mu2020_tigdog18"]["vertex_idx"]
    frames_dir = Path(frames_dir)
    recs = []
    files = sorted(frames_dir.glob("*_kpts.npy"))
    if limit:
        files = files[:limit]
    for f in files:
        stem = f.name[: -len("_kpts.npy")]
        m = PAT.match(stem)
        a = np.load(f, allow_pickle=False)
        seg = frames_dir / (stem + "_seg.png")
        bbox, bsrc, W, H = None, "mask", 640, 480
        if seg.exists():
            with Image.open(seg) as im:
                W, H = im.size
                ys, xs = np.nonzero(np.asarray(im.convert("L")) > 127)
            if len(xs):
                bbox = [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
        if bbox is None:
            bsrc = "vertices"
            inside = a[(a[:, 0] >= 0) & (a[:, 0] < W) & (a[:, 1] >= 0) & (a[:, 1] < H)]
            bbox = [float(inside[:, 0].min()), float(inside[:, 1].min()), float(np.ptp(inside[:, 0])), float(np.ptp(inside[:, 1]))]
        src = [(float(a[i, 0]), float(a[i, 1]), 2 if a[i, 2] > 0.5 else 1) for i in idx]
        anim = m.group(3) if m else None
        extra = {"animation": anim, "texture": "ori" if stem.startswith("ori_") else "random",
                 "cam_params": [float(m.group(k)) for k in (4, 5, 6, 7)] if m else None,
                 "cam_params_doc": "file name: anim time, then 3 camera numbers (distance, elevation, azimuth per README; not verified)"}
        rid = "mu2020_" + re.sub(r"[^A-Za-z0-9_.-]", "_", stem.replace(".png", ""))
        recs.append(ImageRec(id=rid, source="mu2020", source_image=stem + "_img.png", img_w=W, img_h=H,
                             split_hint="all", horse_id="mu2020_mesh", video_id=anim,
                             instances=[Instance(src_kpts=src, bbox=bbox, bbox_source=bsrc)], extra=extra))
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-dir", required=True, help="extracted horse_combineds5r5_texture/ (kpts.npy + seg.png)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default=None)
    ap.add_argument("--archive", default=None)
    ap.add_argument("--archive-sha256", default=None, help="known sha256 instead of hashing a 4.4 GB file")
    a = ap.parse_args(argv)
    maps = load_maps(a.maps)
    w = Writer(a.out, "mu2020", "mu2020_tigdog18", maps, LICENCES["mu2020"]).convert(load(a.frames_dir, maps))
    arch = {a.archive: a.archive_sha256 or sha256_file(a.archive)} if a.archive else {}
    return w.finish(arch, {"visibility": "vertex depth test: 1 -> 2, 0 -> 1, out of frame -> 0"})


if __name__ == "__main__":
    print(main())
