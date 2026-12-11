"""For real val frames: are consecutive frames with identical labels also near-identical images? Usage: a01_real_copy_check.py <repo_root>"""
import sys, glob, os, numpy as np
from PIL import Image
R = sys.argv[1]; L = sorted(glob.glob(f"{R}/datasets/noctalo22/labels/val/*.txt"))
def lab(f):
    t = open(f).read().split(); return np.array(t[:71], float) if len(t) >= 71 else None
def img(f): return np.asarray(Image.open(f.replace("/labels/", "/images/")[:-4] + ".jpg").convert("L").resize((160, 120)), float)
rows = []
for a, b in zip(L, L[1:]):
    na, nb = os.path.basename(a)[:-4], os.path.basename(b)[:-4]
    if na.rsplit("_", 1)[0] != nb.rsplit("_", 1)[0]: continue
    la, lb = lab(a), lab(b)
    if la is None or lb is None: continue
    same = np.allclose(la, lb); d = np.abs(img(a) - img(b)); rows.append((na, nb, same, d.mean(), (d > 25).mean()))
for g in (True, False):
    r = [x for x in rows if x[2] == g]
    if r: print(f"identical labels={g}: pairs {len(r)}, image mean abs diff {np.mean([x[3] for x in r]):.1f} (max {max(x[3] for x in r):.1f}), share of pixels changed >25: {np.mean([x[4] for x in r]):.3f} (max {max(x[4] for x in r):.3f})")
for x in rows:
    if x[2] and x[4] > 0.03: print("identical label but image changed:", x[0], x[1], f"{x[3]:.1f}", f"{x[4]:.3f}")
