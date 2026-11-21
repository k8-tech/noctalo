"""README checks for a generated folder (stills or clips): python check_labels.py <dataset_dir>
Format of every label file, v=2 points inside the stall zone, box from vertices against the pixel box (needs the meta files
written by gen.py; box_diff_px is there for the rigged horse always and for the procedural one with CHECK_BBOX=1),
and for clips: every clip file lists frames that exist, with consecutive numbers.
The visibility table is printed by check_vis.py."""
import sys, json, glob, os
import numpy as np
from PIL import Image
d = sys.argv[1]; W, H = 640, 480      # frame size is read from each mask below (it differs between aspect ratios)
fs = sorted(glob.glob(f"{d}/labels/train/*.txt")); bad = []; cnt = {0: 0, 1: 0, 2: 0}; v2out = 0
for f in fs:
    base = os.path.basename(f)[:-4]; lines = open(f).read().strip().split("\n"); v = lines[0].split()
    ok = len(lines) == 1 and len(v) == 71 and v[0] == "0" and all(0 <= float(x) <= 1 for x in v[1:5])
    mk = np.asarray(Image.open(f"{d}/masks/train/{base}.png")); H, W = mk.shape
    for p in ("images", "raw"):      # both pictures exist and have the size of the mask
        fn = f"{d}/{p}/train/{base}.jpg"; ok &= os.path.exists(fn) and Image.open(fn).size == (W, H)
    if len(v) == 71:
        for j in range(22):
            x, y, vis = float(v[5 + 3 * j]), float(v[6 + 3 * j]), int(float(v[7 + 3 * j])); cnt[vis] = cnt.get(vis, 0) + 1
            ok &= 0 <= x <= 1 and 0 <= y <= 1 and vis in (0, 1, 2) and (vis != 0 or (x == 0 and y == 0))
            if vis == 2 and mk[min(int(y * H), H - 1), min(int(x * W), W - 1)] == 0: v2out += 1
        ok &= sum(1 for j in range(22) if int(float(v[7 + 3 * j])) == 2) >= 3 and min(float(v[3]) * W, float(v[4]) * H) >= 24
    if not ok: bad.append(base)
print(f"label files: {len(fs)}; bad format or unlabelable: {len(bad)} {bad[:5]}")
print(f"points v=2 / v=1 / v=0: {cnt[2]} / {cnt[1]} / {cnt[0]}; v=2 outside the zone: {v2out}")
meta = [m for p in sorted(glob.glob(f"{d}/meta_*.json")) for m in json.load(open(p))]
ds = np.abs(np.array([m["box_diff_px"] for m in meta if "box_diff_px" in m], dtype=float)).ravel()
if len(ds):
    print(f"box from vertices and hair vs pixel box, {len(ds)} sides: mean {ds.mean():.2f} px, 95% within {np.quantile(ds, 0.95):.1f} px, max {ds.max():.1f} px")
clips = sorted(glob.glob(f"{d}/clips/*.json"))
if clips:
    okc = 0; nfr = 0
    for c in clips:
        j = json.load(open(c)); fr = j["frames"]; nfr += len(fr)
        okc += all(os.path.exists(f"{d}/labels/train/{n}.txt") for n in fr) and [int(n[-3:]) for n in fr] == list(range(len(fr))) \
               and bool(j["posture"]) and isinstance(j["actions"], list) and j["fps"] > 0
    print(f"clips: {len(clips)}, complete and consistent: {okc}; frames listed: {nfr}; labels on disk: {len(fs)}")
    for c in clips:
        j = json.load(open(c)); print(f"   {j['clip']:<32} {len(j['frames']):>3} frames @ {j['fps']:g} fps  posture={j['posture']}  actions={','.join(j['actions']) or '-'}")
