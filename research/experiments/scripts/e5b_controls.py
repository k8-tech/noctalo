"""E5b: controls for the embedding gap + false positives of pose_v1 on the 9 empty real frames at low conf."""
import sys, json, glob, numpy as np, cv2
sys.path.insert(0, "/home/user/exp"); from lib import *
from ultralytics import YOLO
exec(open("/home/user/exp/e5_domain_gap.py").read().split("# ---------- embedding gap ----------")[1].split("rng = np.random")[0])
rng = np.random.default_rng(1); R = {}
sv = embed([it["img"] for it in syn_items()]); ss = embed([it["img"] for it in syn_items(seq=True)])
rr = [dict(img=p, group=group_of(p)) for p in sorted(glob.glob(f"{RAW}/*.jpg"))]; re = embed([it["img"] for it in rr]); g = np.array([it["group"] for it in rr])
p = rng.permutation(100); R["clf_synval_half_vs_half (should be ~0.5)"] = dom_clf(sv[p[:50]], sv[p[50:]])
R["FD32_synval_vs_synseq"] = round(fd(sv, ss), 2); R["FD32_real_day_vs_night_raw"] = round(fd(re[g == "day"], re[g == "night"]), 2)
R["FD32_real_day_vs_wyze_raw"] = round(fd(re[g == "day"], re[g == "wyze"]), 2)
R["FD32_synval_vs_real_raw"] = round(fd(sv, re), 2); R["FD32_synseq_vs_real_raw"] = round(fd(ss, re), 2)
for gg in ("day", "night", "wyze"): R[f"FD32_syn_all_vs_real_raw_{gg}"] = round(fd(np.vstack([sv, ss]), re[g == gg]), 2)
M = YOLO(POSE_W); fp = {}
for it in real_items():
    if it["gt"] is None:
        r = M.predict(it["img"], imgsz=640, conf=0.001, device="cpu", verbose=False)[0]; fp[it["name"]] = round(float(r.boxes.conf.max()), 3) if len(r.boxes) else 0.0
R["pose_v1_top_score_on_empty_frames"] = fp
sc = []
for it in real_items():
    if it["gt"] is not None:
        r = M.predict(it["img"], imgsz=640, conf=0.001, device="cpu", verbose=False)[0]
        b = r.boxes; s = [float(c) for c, bb in zip(b.conf, b.xyxy) if iou(bb.numpy(), it["gt"]["box"]) >= 0.3]; sc.append((it["group"], max(s) if s else 0.0))
R["pose_v1_score_of_true_horse_median_by_group"] = {gg: round(float(np.median([s for q, s in sc if q == gg])), 3) for gg in ("day", "night", "wyze")}
json.dump(R, open("/home/user/exp/out/e5b_controls.json", "w"), indent=1); print(json.dumps(R, indent=1))
