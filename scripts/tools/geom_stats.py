"""Box geometry of generated labels against the real labelled frames (same quantities as research/scripts/a01_label_stats.py and E5):
box area / frame area, box centre x / y, box touching the frame edge, visible points per instance, night share.
python scripts/tools/geom_stats.py <gen_out_dir> [<gen_out_dir> ...] [--real datasets/noctalo22/labels/val] [--fig out.png] [--json out.json]
Works on dry runs (gen.py --dry 1) and on rendered output (labels/train + meta_*.json)."""
import sys, os, glob, json
import numpy as np
args = sys.argv[1:]; opt = {}
for k in ("--real", "--fig", "--json"):
    if k in args: j = args.index(k); opt[k] = args[j + 1]; del args[j:j + 2]
REAL = opt.get("--real", "datasets/noctalo22/labels/val")

def rows_of_labels(files, night_of=lambda n: None):
    R = []
    for f in files:
        t = open(f).read().split()
        if len(t) < 71: continue
        v = np.array(t[:71], float); kp = v[5:].reshape(22, 3); n = os.path.basename(f)[:-4]
        R.append(dict(name=n, box=v[1:5], v2=int((kp[:, 2] == 2).sum()), night=night_of(n)))
    return R

def summarize(R):
    if not R: return {}
    b = np.array([r["box"] for r in R]); area = b[:, 2] * b[:, 3]; x1, y1, x2, y2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    touch = (x1 < 0.005) | (y1 < 0.005) | (x2 > 0.995) | (y2 > 0.995); nt = [r["night"] for r in R if r["night"] is not None]
    q = lambda a: [round(float(np.percentile(a, p)), 3) for p in (10, 50, 90)]
    return dict(n=len(R), area_p10_50_90=q(area), cx_p10_50_90=q(b[:, 0]), cy_p10_50_90=q(b[:, 1]), touch_edge=round(float(touch.mean()), 3),
                v2_mean=round(float(np.mean([r["v2"] for r in R])), 1), night_share=round(float(np.mean(nt)), 3) if nt else None, _b=b)

out = {}
real = rows_of_labels(sorted(glob.glob(f"{REAL}/*.txt")), lambda n: n.startswith("night"))
out["real_all"] = summarize(real)
for g, pre in (("real_day", "day_stable"), ("real_night", "night"), ("real_wyze", "day_wyze")): out[g] = summarize([r for r in real if r["name"].startswith(pre)])
for d in args:
    meta = {}
    for mf in glob.glob(f"{d}/meta_*.json"):
        for m in json.load(open(mf)): meta[m["image"]] = m
    R = rows_of_labels(sorted(glob.glob(f"{d}/labels/train/*.txt")), lambda n: bool(meta.get(n, {}).get("night")) if n in meta else None)
    tag = os.path.basename(os.path.normpath(d)); out[tag] = summarize(R)
    for split in ("train", "val_iid", "val_ood"):
        S = [r for r in R if meta.get(r["name"], {}).get("split", "train") == split]
        if S and split != "train": out[f"{tag}:{split}"] = summarize(S)
    for lens in ("cctv", "fisheye"):
        S = [r for r in R if meta.get(r["name"], {}).get("camera", {}).get("lens") == lens]
        if S: out[f"{tag}:{lens}"] = summarize(S)
    for night in (False, True):
        S = [r for r in R if r["night"] is night]
        if S: out[f"{tag}:{'night' if night else 'day'}"] = summarize(S)
print("| set | n | box area p10 / p50 / p90 | centre x p50 | centre y p10 / p50 / p90 | touches edge | v=2 per inst | night |")
print("|---|---|---|---|---|---|---|---|")
for k, o in out.items():
    if not o: continue
    a, cx, cy = o["area_p10_50_90"], o["cx_p10_50_90"], o["cy_p10_50_90"]
    print(f"| {k} | {o['n']} | {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f} | {cx[1]:.2f} | {cy[0]:.2f} / {cy[1]:.2f} / {cy[2]:.2f} | {o['touch_edge']:.0%} | {o['v2_mean']} | {o['night_share']} |")
if "--fig" in opt:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); cols = {"real_day": "#d08c2b", "real_night": "#555555", "real_wyze": "#b5452f"}
    syn = [k for k in out if ":" not in k and not k.startswith("real")]
    for i, k in enumerate(syn + list(cols)):
        o = out.get(k)
        if not o: continue
        b = o["_b"]; c = cols.get(k, f"C{i}")
        ax[0].hist(b[:, 2] * b[:, 3], bins=np.linspace(0, 0.6, 31), alpha=.5, density=True, label=k, color=c)
        ax[1].scatter(b[:, 0], b[:, 1], s=10 if k.startswith("real") else 6, alpha=.7, label=k, color=c)
    ax[0].set_xlabel("box area / frame area"); ax[0].legend(fontsize=7); ax[1].set_xlim(0, 1); ax[1].set_ylim(1, 0); ax[1].set_title("box centre"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(opt["--fig"], dpi=110)
if "--json" in opt: json.dump({k: {kk: vv for kk, vv in o.items() if not kk.startswith("_")} for k, o in out.items()}, open(opt["--json"], "w"), indent=1)
