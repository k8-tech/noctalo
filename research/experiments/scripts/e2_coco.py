"""E2: off-the-shelf COCO detectors on the real frames (masked = as in val set, and raw unmasked copies).
found = top-scoring box of the class set with IoU>=0.3 to GT (same rule as eval_v1), at several conf thresholds.
Also: 'any class' top box, 'animal' classes (15 cat,16 dog,17 horse,18 sheep,19 cow,20 elephant,21 bear,22 zebra,23 giraffe),
and what class the best-IoU box gets labelled as. Saves boxes for E3."""
import json, sys, time, collections, pickle, numpy as np, cv2
sys.path.insert(0, "/home/user/exp"); from lib import *
from ultralytics import YOLO
OUT = "/home/user/exp/out"; os.makedirs(OUT, exist_ok=True)
ANIMAL = {15, 16, 17, 18, 19, 20, 21, 22, 23}
R = {}; BOX = {}
for mname in ["yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolo26s", "yolo26m", "yolo26l"]:
    M = YOLO(f"/home/user/exp/w/{mname}.pt")
    for variant in ("masked", "raw"):
        items = real_items(raw=(variant == "raw"))
        for imgsz in ((640, 960) if mname in ("yolo11m", "yolo26m") else (640,)):
            t = time.time(); dets = []
            for it in items:
                r = M.predict(it["img"], imgsz=imgsz, conf=0.01, device="cpu", verbose=False)[0]
                dets.append(np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None], r.boxes.cls.cpu().numpy()[:, None]], 1))
            key = f"{mname}_{variant}_{imgsz}"; BOX[key] = dets; rep = {}
            for sel_name, sel in (("horse", {17}), ("animal", ANIMAL), ("any", None)):
                for c in (0.25, 0.1, 0.05):
                    cnt = collections.Counter(); tot = collections.Counter()
                    for it, d in zip(items, dets):
                        if it["gt"] is None: continue
                        dd = d[(d[:, 4] >= c) & (np.isin(d[:, 5], list(sel)) if sel else True)]
                        for g in (it["group"], "ALL"):
                            tot[g] += 1
                            if len(dd) and iou(dd[dd[:, 4].argmax(), :4], it["gt"]["box"]) >= 0.3: cnt[g] += 1
                    rep[f"{sel_name}@{c}"] = {g: round(cnt[g] / tot[g], 3) for g in tot}
            # oracle: any horse box (not only top) with IoU>=0.5 at conf 0.25 -> recall
            labs = collections.Counter()
            fp = 0
            for it, d in zip(items, dets):
                if it["gt"] is None:
                    fp += int(((d[:, 4] >= 0.25) & (d[:, 5] == 17)).any()); continue
                ious = [iou(b[:4], it["gt"]["box"]) for b in d] if len(d) else []
                if ious and max(ious) >= 0.3: b = d[int(np.argmax(ious))]; labs[f"{it['group']}:{int(b[5])}"] += 1
                else: labs[f"{it['group']}:none"] += 1
            rep["class_of_best_iou_box(conf>=0.01)"] = dict(labs); rep["empty_frames_with_horse_box@0.25"] = fp
            R[key] = rep
            print(key, round(time.time() - t), "s", "horse@0.25", rep["horse@0.25"], "horse@0.05", rep["horse@0.05"], "animal@0.25", rep["animal@0.25"], flush=True)
json.dump(R, open(f"{OUT}/e2_coco.json", "w"), indent=1)
pickle.dump(BOX, open(f"{OUT}/e2_boxes.pkl", "wb"))
