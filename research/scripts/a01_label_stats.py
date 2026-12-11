"""Audit helper (01_audit_and_quality.md): statistics of YOLO-pose 22-kpt label files, synthetic vs real.
Usage: python3 a01_label_stats.py <repo_root> <fig_dir>"""
import sys, glob, os, json, collections
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R, FIG = sys.argv[1], sys.argv[2]
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
def load(lab_glob, img_dir_fn):
    rows = []
    for lf in sorted(glob.glob(lab_glob)):
        t = open(lf).read().split()
        if len(t) < 71: continue
        v = np.array(t[:71], float); img = img_dir_fn(lf)
        w, h = Image.open(img).size if img and os.path.exists(img) else (640, 480)
        rows.append(dict(name=os.path.basename(lf)[:-4], box=v[1:5], kp=v[5:].reshape(22, 3), w=w, h=h))
    return rows
sets = {
 "syn_val (v1, 100)": load(f"{R}/datasets/noctalo22_v1/labels/val/*.txt", lambda l: l.replace("/labels/", "/images/")[:-4] + ".jpg"),
 "syn_seq (v1, 100)": load(f"{R}/datasets/noctalo22_v1/test_sequences/seq_*/labels/*.txt", lambda l: l.replace("/labels/", "/images/")[:-4] + ".jpg"),
 "syn_review30": load(f"{R}/out/review30/labels/*/*.txt", lambda l: l.replace("/labels/", "/images/")[:-4] + ".jpg") or load(f"{R}/out/review30/labels/*.txt", lambda l: None),
 "real_all (76)": load(f"{R}/datasets/noctalo22/labels/val/*.txt", lambda l: l.replace("/labels/", "/images/")[:-4] + ".jpg"),
}
real = sets["real_all (76)"]
sets["real_day (35)"] = [r for r in real if r["name"].startswith("day_stable")]
sets["real_night (36)"] = [r for r in real if r["name"].startswith("night")]
sets["real_wyze (5)"] = [r for r in real if r["name"].startswith("day_wyze")]
out = {}
for k, rows in sets.items():
    if not rows: continue
    b = np.array([r["box"] for r in rows]); kp = np.array([r["kp"] for r in rows])
    area = b[:, 2] * b[:, 3]; vis = kp[..., 2]
    # labelled keypoints (v>0) outside their own box (normalised coords)
    x1, y1, x2, y2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    lab = vis > 0
    outside = lab & ((kp[..., 0] < x1[:, None] - 0.005) | (kp[..., 0] > x2[:, None] + 0.005) | (kp[..., 1] < y1[:, None] - 0.005) | (kp[..., 1] > y2[:, None] + 0.005))
    touch = (x1 < 0.01) | (y1 < 0.01) | (x2 > 0.99) | (y2 > 0.99)
    out[k] = dict(n=len(rows), area_med=float(np.median(area)), area_p10=float(np.percentile(area, 10)), area_p90=float(np.percentile(area, 90)),
                  cx_med=float(np.median(b[:, 0])), cy_med=float(np.median(b[:, 1])), aspect_med=float(np.median(b[:, 2] * rows[0]["w"] / (b[:, 3] * rows[0]["h"]))),
                  touch_edge=float(touch.mean()), v2=float((vis == 2).mean()), v1=float((vis == 1).mean()), v0=float((vis == 0).mean()),
                  lab_per_inst=float(lab.sum(1).mean()), v2_per_inst=float((vis == 2).sum(1).mean()), kp_outside_box=float(outside.sum() / max(lab.sum(), 1)),
                  per_kpt_v2={n: round(float((vis[:, j] == 2).mean()), 2) for j, n in enumerate(KPT)},
                  per_kpt_lab={n: round(float((vis[:, j] > 0).mean()), 2) for j, n in enumerate(KPT)})
    out[k]["_b"] = b; out[k]["_vis"] = vis
# real labels: identical coordinates between consecutive frames (copy-paste risk) and per-frame jump
def seqstats(rows):
    same = tot = 0
    for a, c in zip(rows, rows[1:]):
        if a["name"].rsplit("_", 1)[0] != c["name"].rsplit("_", 1)[0]: continue
        for j in range(22):
            if a["kp"][j, 2] > 0 and c["kp"][j, 2] > 0:
                tot += 1; same += np.allclose(a["kp"][j, :2], c["kp"][j, :2], atol=1e-6)
    return same, tot
s, t = seqstats(real); print(f"real: identical kpt coords in consecutive frames: {s}/{t} = {s/max(t,1):.2f}")
s, t = seqstats(sets["syn_seq (v1, 100)"]); print(f"syn seq: identical kpt coords in consecutive frames: {s}/{t} = {s/max(t,1):.2f}")
# identical boxes
rb = [tuple(np.round(r["box"], 4)) for r in real]; print("real: distinct boxes", len(set(rb)), "of", len(rb))
print("real: distinct (box,kp) vectors", len(set(tuple(np.round(np.r_[r['box'], r['kp'].ravel()], 4)) for r in real)))
tab = ["| набор | n | площадь bbox, медиана (p10-p90), доля кадра | центр x / y (медиана) | bbox касается края | v=2 / v=1 / v=0 | размечено точек на экз. | v=2 на экз. | размеченные точки вне bbox |", "|---|---|---|---|---|---|---|---|---|"]
for k, o in out.items():
    tab.append(f"| {k} | {o['n']} | {o['area_med']:.3f} ({o['area_p10']:.3f}-{o['area_p90']:.3f}) | {o['cx_med']:.2f} / {o['cy_med']:.2f} | {o['touch_edge']:.0%} | {o['v2']:.2f} / {o['v1']:.2f} / {o['v0']:.2f} | {o['lab_per_inst']:.1f} | {o['v2_per_inst']:.1f} | {o['kp_outside_box']:.1%} |")
print("\n".join(tab))
keys = [k for k in out if not k.startswith("syn_review")]
print("\n| точка | " + " | ".join(keys) + " |"); print("|---" * (len(keys) + 1) + "|")
for n in KPT: print(f"| {n} | " + " | ".join(f"{out[k]['per_kpt_lab'][n]:.2f} ({out[k]['per_kpt_v2'][n]:.2f})" for k in keys) + " |")
# figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for k, c in (("syn_val (v1, 100)", "#3b6ea5"), ("syn_seq (v1, 100)", "#8fb3d9"), ("real_day (35)", "#d08c2b"), ("real_night (36)", "#5a5a5a"), ("real_wyze (5)", "#b5452f")):
    if k not in out: continue
    b = out[k]["_b"]; ax[0].hist(b[:, 2] * b[:, 3], bins=np.linspace(0, 0.8, 33), alpha=.55, label=k, color=c, density=True)
    ax[1].scatter(b[:, 0], b[:, 1], s=14, alpha=.7, label=k, color=c)
ax[0].set_xlabel("bbox area / image area"); ax[0].legend(fontsize=7); ax[0].set_title("bbox size")
ax[1].set_xlim(0, 1); ax[1].set_ylim(1, 0); ax[1].set_xlabel("bbox centre x"); ax[1].set_ylabel("bbox centre y"); ax[1].set_title("bbox centre position"); ax[1].legend(fontsize=7)
x = np.arange(22); wd = 0.4
ax[2].bar(x - wd / 2, [(out["syn_val (v1, 100)"]["_vis"][:, j] == 2).mean() for j in range(22)], wd, label="syn_val v=2", color="#3b6ea5")
ax[2].bar(x + wd / 2, [(out["real_all (76)"]["_vis"][:, j] == 2).mean() for j in range(22)], wd, label="real v=2", color="#d08c2b")
ax[2].set_xticks(x); ax[2].set_xticklabels(KPT, rotation=90, fontsize=7); ax[2].set_title("share of instances with v=2"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/a01_bbox_vis_syn_vs_real.png", dpi=110)
json.dump({k: {kk: vv for kk, vv in o.items() if not kk.startswith("_")} for k, o in out.items()}, open(f"{FIG}/a01_label_stats.json", "w"), indent=1)
