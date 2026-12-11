"""Share of labelled keypoints that fall in the grey-painted area (114,114,114) of the model input, real vs synthetic val. Usage: a01_zone_cut.py <repo_root>"""
import sys, glob, os, numpy as np, collections
from PIL import Image
R = sys.argv[1]
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
for name, pat in (("real", f"{R}/datasets/noctalo22/labels/val/*.txt"), ("syn_val", f"{R}/datasets/noctalo22_v1/labels/val/*.txt")):
    grp = collections.defaultdict(lambda: [0, 0]); per = collections.Counter(); frames_with = collections.Counter(); nf = collections.Counter()
    for lf in sorted(glob.glob(pat)):
        t = open(lf).read().split()
        if len(t) < 71: continue
        n = os.path.basename(lf)[:-4]; g = n.rsplit("_", 1)[0]; im = np.asarray(Image.open(lf.replace("/labels/", "/images/")[:-4] + ".jpg").convert("RGB")).astype(int)
        h, w = im.shape[:2]; kp = np.array(t[5:71], float).reshape(22, 3); nf[g] += 1; any_ = False
        for j in range(22):
            if kp[j, 2] == 0: continue
            x, y = min(int(kp[j, 0] * w), w - 1), min(int(kp[j, 1] * h), h - 1); patch = im[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
            grey = np.all(np.abs(patch - 114) <= 6); grp[g][0] += grey; grp[g][1] += 1
            if grey: per[KPT[j]] += 1; any_ = True
        frames_with[g] += any_
    for g, (a, b) in sorted(grp.items()): print(f"{name} {g}: labelled kpts in grey area {a}/{b} = {a / b:.1%}; frames with >=1 such kpt {frames_with[g]}/{nf[g]}")
    print("  most often:", per.most_common(6))
