"""OKS between the blind 'second look' AI annotation (real/v2/second_look) and the final real labels (datasets/noctalo22/labels/val),
with ultralytics' formula (area = 0.53*w*h of the GT box). Sigma sets: ultralytics default for kpt_shape != 17 (1/22 each)
and a COCO-mapped set (values of ultralytics OKS_SIGMA mapped by analogy: eye .025, nose .026, ear .035, shoulder .079,
carpus .072 (elbow), front hoof .062 (wrist), stifle .107 (hip), hock .087 (knee), hind hoof .089 (ankle); body points .079,
tail_tip .089) - the mapping is ours, illustrative only. Usage: a01_oks_label_noise.py <repo_root>"""
import sys, glob, json, os, numpy as np
from PIL import Image
R = sys.argv[1]
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
coco = dict(l_eye=.025, r_eye=.025, nose=.026, l_ear=.035, r_ear=.035, l_shoulder=.079, r_shoulder=.079, l_carpus=.072, r_carpus=.072, l_front_hoof=.062, r_front_hoof=.062,
            l_stifle=.107, r_stifle=.107, l_hock=.087, r_hock=.087, l_hind_hoof=.089, r_hind_hoof=.089, neck=.079, withers=.079, croup=.079, tail_base=.079, tail_tip=.089)
S = {"1/22 (ultralytics default)": np.full(22, 1 / 22), "COCO-mapped": np.array([coco[k] for k in KPT])}
res = {k: [] for k in S}; pck = []; rows = []
for f in sorted(glob.glob(f"{R}/real/v2/second_look/*.json")):
    n = os.path.basename(f)[:-5]; lf = f"{R}/datasets/noctalo22/labels/val/{n}.txt"
    if not os.path.exists(lf): continue
    t = open(lf).read().split()
    if len(t) < 71: continue
    w, h = Image.open(f"{R}/datasets/noctalo22/images/val/{n}.jpg").size
    v = np.array(t[:71], float); bw, bh = v[3] * w, v[4] * h; gt = v[5:].reshape(22, 3).copy(); gt[:, 0] *= w; gt[:, 1] *= h
    b = json.load(open(f))["kpts"]; pr = np.array([b.get(k, [0, 0, 0]) for k in KPT], float)
    m = (gt[:, 2] > 0) & (pr[:, 2] > 0)
    if m.sum() == 0: continue
    d2 = ((gt[:, :2] - pr[:, :2]) ** 2).sum(1); area = 0.53 * bw * bh
    for k, sg in S.items():
        e = d2 / (2 * sg) ** 2 / area / 2; res[k].append(float(np.exp(-e)[m].mean()))
    diag = np.hypot(bw, bh); pck.append(float((np.sqrt(d2[m]) <= 0.1 * diag).mean()))
    rows.append((n, int(m.sum()), round(float(np.sqrt(d2[m]).mean()), 1), round(float(np.sqrt(d2[m]).mean() / diag), 3)))
print("frames compared:", len(rows))
for k, v in res.items(): print(f"OKS sigma={k}: mean {np.mean(v):.3f}, median {np.median(v):.3f}, share OKS>=0.5: {np.mean(np.array(v) >= 0.5):.2f}, >=0.75: {np.mean(np.array(v) >= 0.75):.2f}")
print(f"PCK@0.1 (bbox diag) of the second look vs the final labels: mean {np.mean(pck):.3f}")
print("mean px / diag per group:", {g: round(float(np.mean([r[3] for r in rows if r[0].startswith(g)])), 3) for g in ("day_stable", "night", "day_wyze")})
