"""Build datasets/noctalo22: train = out/pilot (synthetic), val = real labelled frames with the stall zone painted grey (114,114,114).
Night frames: annot_v2 (v2). Day frames: annot (v1; not redone). Originals in real_val/images are not modified."""
import json, os, glob, shutil, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
from lib import NAMES, ZONES, cam, inzone, ROOT
P = os.path.dirname(ROOT); D = P + "/datasets/noctalo22"
EXCLUDE = {f"night_stable1_{i:03d}" for i in range(30, 36)} | {"day_wyze_003", "day_wyze_010"}
UNRELIABLE_NIGHT = ("r_shoulder", "r_stifle", "r_hock")      # hidden-by-body guesses, >20% disagreement with the blind second look
for s in ("images/train", "images/val", "labels/train", "labels/val"): os.makedirs(f"{D}/{s}", exist_ok=True)
for f in glob.glob(P + "/out/pilot/images/train/*"): shutil.copy2(f, f"{D}/images/train/")
for f in glob.glob(P + "/out/pilot/labels/train/*"): shutil.copy2(f, f"{D}/labels/train/")
rows = []
srcs = {}
for d_ in ("annot", "annot_v3_day", "annot_v2"):          # later folders override earlier ones: v1 < v3_day (day_stable1, propagated) < v2 (night)
    for f in glob.glob(f"{ROOT}/{d_}/*.json"): srcs[os.path.basename(f)[:-5]] = d_
for n, d in sorted(srcs.items()):
    if n in EXCLUDE: rows.append((n, "excluded")); continue
    a = json.load(open(f"{ROOT}/{d}/{n}.json")); im = Image.open(f"{ROOT}/images/val/{n}.jpg").convert("RGB"); W, H = im.size
    poly = [tuple(p) for p in ZONES[cam(n)]]
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).polygon(poly, fill=255)
    out = np.array(im); out[np.array(m) == 0] = 114; Image.fromarray(out).save(f"{D}/images/val/{n}.jpg", quality=95)
    k = a["kpts"]
    if not k or not a.get("box"):
        open(f"{D}/labels/val/{n}.txt", "w").close(); rows.append((n, "empty")); continue
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    b = a["box"]; b = [max(b[0], min(xs), 0), max(b[1], min(ys), 0), min(b[2], max(xs), W), min(b[3], max(ys), H)]
    parts = [f"{(b[0]+b[2])/2/W:.6f}", f"{(b[1]+b[3])/2/H:.6f}", f"{(b[2]-b[0])/W:.6f}", f"{(b[3]-b[1])/H:.6f}"]
    nv = 0
    for name in NAMES:
        x, y, v = k.get(name, [0, 0, 0])
        if d == "annot_v2" and name in UNRELIABLE_NIGHT: x, y, v = 0, 0, 0
        if v == 2 and not inzone(poly, x, y): v = 1
        if v == 0: x = y = 0
        else: nv += 1
        parts += [f"{min(max(x/W, 0), 1):.6f}", f"{min(max(y/H, 0), 1):.6f}", str(int(v))]
    line = "0 " + " ".join(parts)
    open(f"{D}/labels/val/{n}.txt", "w").write(line + "\n"); rows.append((n, f"labelled, {nv} pts, src={d}"))
# Real frames without any label: never used for training; kept (grey-masked, no label files) as an unlabelled test pool.
os.makedirs(f"{D}/images/test_unlabelled", exist_ok=True)
unl = sorted(os.path.basename(f)[:-4] for f in glob.glob(ROOT + "/images/val/*.jpg") if os.path.basename(f)[:-4] not in srcs)
for n in unl:
    im = Image.open(f"{ROOT}/images/val/{n}.jpg").convert("RGB")
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).polygon([tuple(p_) for p_ in ZONES[cam(n)]], fill=255)
    o = np.array(im); o[np.array(m) == 0] = 114; Image.fromarray(o).save(f"{D}/images/test_unlabelled/{n}.jpg", quality=95)
open(f"{D}/test_unlabelled.txt", "w").write("\n".join(unl) + "\n")
json.dump({"train": "synthetic out/pilot only", "val_labelled": sorted(n for n, r in rows if r.startswith("labelled")), "val_empty": sorted(n for n, r in rows if r == "empty"),
           "excluded_from_val_not_for_training": sorted(EXCLUDE), "test_unlabelled_not_for_training": unl}, open(ROOT + "/v2/split.json", "w"), ensure_ascii=False, indent=1)
print(len(unl), "unlabelled real frames ->", "images/test_unlabelled")
json.dump(rows, open(ROOT + "/v2/dataset_build.json", "w"), ensure_ascii=False, indent=0)
print(len(rows), sum(r[1].startswith("labelled") for r in rows), "labelled;", sum(r[1] == "empty" for r in rows), "empty;", sum(r[1] == "excluded" for r in rows), "excluded")
