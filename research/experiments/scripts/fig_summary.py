"""Summary figure E1/E3/E4: found rate and PCK@0.1 per group for key configurations."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = json.load(open("out/e1_e4_fullframe.json")); B = json.load(open("out/e3_topdown.json")); base = json.load(open("out/e1_repro.json"))
cfg = [("full frame, conf .25\n(baseline)", base), ("full frame, conf .05", A["baseline"]["conf0.05"]), ("full frame, conf .01", A["baseline"]["conf0.01"]),
       ("full frame CLAHE,\nconf .01", A["clahe"]["conf0.01"]), ("top-down GT box,\nconf .01", B["gt_pad20"]["conf0.01"]),
       ("top-down GT box\n+flip TTA, conf .01", B["gt_pad20_flipTTA"]["conf0.01"]), ("top-down yolo26m\nanimal box, conf .01", B["coco_yolo26m_masked_640_animal@0.1"]["conf0.01"])]
G = [("day", "#257de0"), ("night", "#f47230"), ("wyze", "#00b894"), ("ALL", "#f2a600")]
fig, ax = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True); x = np.arange(len(cfg)); w = 0.2
for k, (m, t) in enumerate((("found_rate", "found (IoU>=0.3), share of 76 horses"), ("pck10_all", "PCK@0.1 (all v>0 points, misses count as wrong)"))):
    for i, (g, c) in enumerate(G):
        ax[k].bar(x + (i - 1.5) * w, [r[g][m] for _, r in cfg], w - 0.02, color=c, label=f"{g} (n={cfg[0][1][g]['images']})")
    ax[k].set_title(t, loc="left", fontsize=10); ax[k].set_ylim(0, 1.05 if k == 0 else 0.6); ax[k].grid(axis="y", color="#e5e5e5"); ax[k].set_axisbelow(True)
    for s in ("top", "right"): ax[k].spines[s].set_visible(False)
ax[0].legend(ncol=4, fontsize=8, frameon=False, loc="upper left"); ax[1].set_xticks(x); ax[1].set_xticklabels([c for c, _ in cfg], fontsize=8)
plt.tight_layout(); plt.savefig("fig/e1_e4_summary.png", dpi=90)
