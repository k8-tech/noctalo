"""Anatomical reference ratios from PFERD 3D markers (C3D), for validate_external.py.

PFERD licence: non-commercial, no redistribution. Only summary ratios are written (no marker data).
Markers sit on the skin (joint centres 2-8 cm deeper), so this is a reference, not ground truth.
Usage: python -I pferd_reference.py --out pferd_reference.json file1.c3d [file2.c3d ...]
"""
import argparse
import json
import re
import sys
from collections import defaultdict

import numpy as np

SEG = {  # ratio name -> ((a, b), (c, d)): |a-b| / |c-d|, marker base names (side prefix filled in)
    "front_shoulder_carpus__carpus_hoof": (("{S}_ShoulderJoint", "{S}_CarpalJoint"), ("{S}_CarpalJoint", "{S}F_Hoof_Front")),
    "front_elbow_carpus__carpus_hoof": (("{S}_ElbowJoint", "{S}_CarpalJoint"), ("{S}_CarpalJoint", "{S}F_Hoof_Front")),
    "hind_stifle_hock__hock_hoof": (("{S}_StifleJoint", "{S}_HockJoint"), ("{S}_HockJoint", "{S}H_Hoof_Front")),
    "hind_hipjoint_hock__hock_hoof": (("{S}_HipJoint", "{S}_HockJoint"), ("{S}_HockJoint", "{S}H_Hoof_Front")),
    "eye_nose__eye_ear": (("{S}_Temple", "{S}_Nostril_In"), ("{S}_Temple", "{S}_Ear_Top")),
    "withers_tailbase__front_carpus_hoof": (("C_Back_1", "C_Tail_1"), ("{S}_CarpalJoint", "{S}F_Hoof_Front")),
    "shoulder_hoof__stifle_hoof": (("{S}_ShoulderJoint", "{S}F_Hoof_Front"), ("{S}_StifleJoint", "{S}H_Hoof_Front")),
    "eye_neckTop1__eye_shoulder": (("{S}_Temple", "C_Neck_Top_1"), ("{S}_Temple", "{S}_ShoulderJoint")),
}


def read_c3d(path, step):
    import c3d
    with open(path, "rb") as f:
        r = c3d.Reader(f)
        labels = [re.sub(r"^ID\d+_", "", l.strip()) for l in r.point_labels]
        labels = [re.sub(r"_\d+$", "", l) for l in labels]
        frames = []
        for i, pts, _ in r.read_frames():
            if i % step == 0:
                frames.append(pts[:, :4].copy())
    return labels, np.stack(frames)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=24, help="every Nth frame (240 Hz -> 10 Hz)")
    a = ap.parse_args(argv)
    per_horse = defaultdict(lambda: defaultdict(list))
    for f in a.files:
        horse = re.search(r"ID_(\d+)", f).group(1)
        labels, fr = read_c3d(f, a.step)
        idx = {l: i for i, l in enumerate(labels)}
        for name, ((p, q), (r_, s)) in SEG.items():
            for S in ("L", "R"):
                ns = [x.format(S=S) for x in (p, q, r_, s)]
                if not all(n in idx for n in ns):
                    continue
                P = [fr[:, idx[n], :3] for n in ns]
                ok = np.all([fr[:, idx[n], 3] >= 0 for n in ns], axis=0)  # residual -1 = missing
                num = np.linalg.norm(P[0] - P[1], axis=1)
                den = np.linalg.norm(P[2] - P[3], axis=1)
                good = ok & (den > 1e-6)
                per_horse[name][horse] += list((num / np.where(den > 0, den, 1))[good])
    out = {"_doc": "PFERD 3D marker length ratios (median, p25, p75, n frames*sides) per horse and pooled. "
                   "Eyes = Temple markers, poll proxy = C_Neck_Top_1 (no C_Poll label in these files).",
           "files": [f.split("/")[-1] for f in a.files], "ratios": {}}
    for name, hs in per_horse.items():
        allv = np.concatenate([np.array(v) for v in hs.values()])
        out["ratios"][name] = {"pooled": [float(np.median(allv)), float(np.percentile(allv, 25)),
                                          float(np.percentile(allv, 75)), int(len(allv))],
                               "per_horse_median": {h: float(np.median(v)) for h, v in sorted(hs.items())}}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["ratios"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
