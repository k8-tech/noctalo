"""Low-level image statistics of generated frames against the E5 table of the real frames (cctv_degrade.E5_REAL): brightness, contrast,
saturation, Laplacian variance (sharpness), Immerkaer noise sigma, 8x8 JPEG blockiness. Colour (day / artificial / twilight) and IR night
are reported apart, because the real day and night cameras differ a lot.
  python scripts/tools/degrade_stats.py <gen_out_dir> [...]                 frames as written (raw/train, not zone-masked)
  python scripts/tools/degrade_stats.py <gen_out_dir> [...] --redevelop     re-develop the kept linear renders (NOCTA_KEEP_LIN=1) with the
                                                                            current lighting.develop + cctv_degrade (for calibration without re-rendering)
  python scripts/tools/degrade_stats.py ... --real real/images/val          also measure real frames (names day_stable*, night*, day_wyze*)
  --save <dir>  write the re-developed frames there (for a look)."""
import sys, os, glob, json, random
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import cctv_degrade as cd
args = sys.argv[1:]; opt = {}
for k in ("--real", "--save"):
    if k in args: j = args.index(k); opt[k] = args[j + 1]; del args[j:j + 2]
REDEV = "--redevelop" in args; args = [a for a in args if a != "--redevelop"]
KEYS = ("brightness", "contrast", "saturation", "lap_var", "noise_sigma", "blockiness")
groups = {}
def add(g, bgr): groups.setdefault(g, []).append(cd.img_stats(bgr))
if "--real" in opt:
    for f in sorted(glob.glob(f"{opt['--real']}/*.jpg")):
        n = os.path.basename(f); g = "real_night" if n.startswith("night") else "real_wyze" if n.startswith("day_wyze") else "real_day"
        add(g, cv2.imread(f))
for d in args:
    tag = os.path.basename(os.path.normpath(d))
    if REDEV:
        import lighting as lt
        if "--save" in opt: os.makedirs(opt["--save"], exist_ok=True)
        for f in sorted(glob.glob(f"{d}/lin/*.npy")):
            j = json.load(open(f[:-4] + ".json")); P = j["P"]; salt = int(f[:-4].rsplit("_", 1)[1])
            im, info = lt.develop(np.load(f).astype(np.float32), P, random.Random(P["seed"]), salt=salt)
            if j.get("cctv"): P = dict(P); C = cd.camera(P, P["seed"] + 17); im, info = lt.develop(np.load(f).astype(np.float32), P, random.Random(P["seed"]), salt=salt); im, _ = cd.apply(im, C, salt=salt)
            else: im = lt.finish(im, random.Random(P["seed"] + 1))
            bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR); add(f"{tag}:{'ir' if P['mode'] == 'ir' else 'colour'}", bgr)
            if "--save" in opt: cv2.imwrite(f"{opt['--save']}/{os.path.basename(f)[:-4]}.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        meta = {}
        for mf in glob.glob(f"{d}/meta_*.json"):
            for m in json.load(open(mf)): meta[m["image"]] = m
        for f in sorted(glob.glob(f"{d}/raw/train/*.jpg")):
            m = meta.get(os.path.basename(f)[:-4], {}); ir = m.get("scene", {}).get("light", {}).get("mode") == "ir"
            add(f"{tag}:{'ir' if ir else 'colour'}", cv2.imread(f))
print("| set | n | " + " | ".join(KEYS) + " |"); print("|---" * (len(KEYS) + 2) + "|")
for g, ref in (("E5 real day", cd.E5_REAL["day"]), ("E5 real night", cd.E5_REAL["night"]), ("E5 synthetic v1", cd.E5_SYN_V1)):
    print(f"| {g} | - | " + " | ".join(f"{ref[k]:.4g}" for k in KEYS) + " |")
for g, L in groups.items():
    print(f"| {g} | {len(L)} | " + " | ".join(f"{np.median([s[k] for s in L]):.4g}" for k in KEYS) + " |")
