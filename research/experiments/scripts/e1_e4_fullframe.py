"""E1 baseline + E4 test-time preprocessing / TTA on FULL real frames with pose_v1 best.pt.
Predict once at conf 0.01, take top-scoring detection, then threshold its score post hoc (argmax unchanged by threshold)."""
import json, sys, time, numpy as np, cv2
sys.path.insert(0, "/home/user/exp"); from lib import *
from ultralytics import YOLO
M = YOLO(POSE_W)
OUT = "/home/user/exp/out"; os.makedirs(OUT, exist_ok=True)

def run(items, prep="none", imgsz=640, flip=False, augment=False):
    preds = []
    for it in items:
        im = pp(cv2.imread(it["img"]), prep)
        r = M.predict(im, imgsz=imgsz, conf=0.01, device="cpu", verbose=False, augment=augment)[0]; p = best_det(r)
        if flip:
            w = im.shape[1]; rf = M.predict(np.ascontiguousarray(im[:, ::-1]), imgsz=imgsz, conf=0.01, device="cpu", verbose=False)[0]; q = best_det(rf)
            if q is not None:
                b = q[0].copy(); b[[0, 2]] = w - q[0][[2, 0]]; k = q[1][FLIP].copy(); k[:, 0] = w - k[:, 0]; q = (b, k, q[2])
                if p is None or (iou(p[0], q[0]) < 0.5 and q[2] > p[2]): p = q
                elif iou(p[0], q[0]) >= 0.5:
                    wa = p[1][:, 2:3] + 1e-6; wb = q[1][:, 2:3] + 1e-6
                    k = p[1].copy(); k[:, :2] = (p[1][:, :2] * wa + q[1][:, :2] * wb) / (wa + wb); k[:, 2] = (p[1][:, 2] + q[1][:, 2]) / 2
                    p = ((p[0] + q[0]) / 2, k, (p[2] + q[2]) / 2)
        preds.append(p)
    return preds

def thr(preds, c): return [p if p is not None and p[2] >= c else None for p in preds]

R = {}
items = real_items(); raw = real_items(raw=True)
cfgs = [("baseline", items, dict()), ("raw_unmasked", raw, dict()),
        ("grey", items, dict(prep="grey")), ("clahe", items, dict(prep="clahe")), ("grey_clahe", items, dict(prep="grey_clahe")),
        ("gamma0.7", items, dict(prep="gamma0.7")), ("gamma1.5", items, dict(prep="gamma1.5")),
        ("sharpen", items, dict(prep="sharpen")), ("blur", items, dict(prep="blur")),
        ("imgsz960", items, dict(imgsz=960)), ("imgsz480", items, dict(imgsz=480)), ("flipTTA", items, dict(flip=True)), ("ultra_augment", items, dict(augment=True))]
for name, its, kw in cfgs:
    t = time.time(); P = run(its, **kw)
    R[name] = {f"conf{c}": score(its, thr(P, c)) for c in (0.25, 0.1, 0.05, 0.01)}
    # false positives on the 9 empty frames
    R[name]["empty_frames_fp_conf0.25"] = sum(1 for it, p in zip(its, P) if it["gt"] is None and p is not None and p[2] >= 0.25)
    print(name, round(time.time() - t), "s", short(R[name]["conf0.25"]), "| conf0.05", short(R[name]["conf0.05"]), flush=True)
json.dump(R, open(f"{OUT}/e1_e4_fullframe.json", "w"), indent=1)
