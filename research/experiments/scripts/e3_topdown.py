"""E3 top-down with pose_v1 + E4 on crops.
Crop source box: GT box (oracle), COCO detector horse box (from E2 pickle), pose_v1 own full-frame box at conf>=0.01 (self two-stage).
Crop = box expanded by PAD*w / PAD*h on each side (clipped), optionally squared; ultralytics letterboxes crop to imgsz (=upscaling).
Top detection in crop at conf>=CONF is mapped back to frame coordinates, then scored with the same rules (IoU>=0.3 + PCK@0.1)."""
import json, sys, time, pickle, numpy as np, cv2
sys.path.insert(0, "/home/user/exp"); from lib import *
from ultralytics import YOLO
M = YOLO(POSE_W); OUT = "/home/user/exp/out"
BOX = pickle.load(open(f"{OUT}/e2_boxes.pkl", "rb"))
items = real_items(); raw = real_items(raw=True)

def crop_box(b, W, H, pad=0.2, square=False):
    x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1
    if square:
        cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(w, h); x1, x2, y1, y2 = cx - s / 2, cx + s / 2, cy - s / 2, cy + s / 2; w = h = s
    x1, y1, x2, y2 = x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h
    return [int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))]

def topdown(its, boxes, prep="none", pad=0.2, square=False, imgsz=640, flip=False):
    P = []
    for it, b in zip(its, boxes):
        if b is None: P.append(None); continue
        im = cv2.imread(it["img"]); H, W = im.shape[:2]; c = crop_box(b, W, H, pad, square)
        cr = pp(np.ascontiguousarray(im[c[1]:c[3], c[0]:c[2]]), prep)
        if cr.shape[0] < 8 or cr.shape[1] < 8: P.append(None); continue
        p = best_det(M.predict(cr, imgsz=imgsz, conf=0.01, device="cpu", verbose=False)[0])
        if flip:
            w = cr.shape[1]; q = best_det(M.predict(np.ascontiguousarray(cr[:, ::-1]), imgsz=imgsz, conf=0.01, device="cpu", verbose=False)[0])
            if q is not None:
                bb = q[0].copy(); bb[[0, 2]] = w - q[0][[2, 0]]; k = q[1][FLIP].copy(); k[:, 0] = w - k[:, 0]; q = (bb, k, q[2])
                if p is None: p = q
                elif iou(p[0], q[0]) >= 0.5:
                    wa = p[1][:, 2:3] + 1e-6; wb = q[1][:, 2:3] + 1e-6; k = p[1].copy(); k[:, :2] = (p[1][:, :2] * wa + q[1][:, :2] * wb) / (wa + wb)
                    p = ((p[0] + q[0]) / 2, k, max(p[2], q[2]))
                elif q[2] > p[2]: p = q
        if p is None: P.append(None); continue
        off = np.array([c[0], c[1]]); bb = p[0].copy(); bb[[0, 2]] += c[0]; bb[[1, 3]] += c[1]; k = p[1].copy(); k[:, :2] += off
        P.append((bb, k, p[2]))
    return P

def thr(P, c): return [p if p is not None and p[2] >= c else None for p in P]

def det_boxes(key, cls_ok=(17,), conf=0.25):
    out = []
    for d in BOX[key]:
        dd = d[(d[:, 4] >= conf) & np.isin(d[:, 5], list(cls_ok))]
        out.append(dd[dd[:, 4].argmax(), :4] if len(dd) else None)
    return out

R = {}
def rec(name, its, P):
    R[name] = {f"conf{c}": score(its, thr(P, c)) for c in (0.25, 0.05, 0.01)}
    R[name]["pck_ignoring_iou_conf0.01"] = score(its, thr(P, 0.01), require_found=False)
    print(name, "c.25", short(R[name]["conf0.25"]), "| c.01", short(R[name]["conf0.01"]), flush=True)

gt_boxes = [it["gt"]["box"] if it["gt"] else None for it in items]
# full-frame self boxes at conf>=0.01
self_boxes = [ (lambda p: p[0] if p else None)(best_det(M.predict(it["img"], imgsz=640, conf=0.01, device="cpu", verbose=False)[0])) for it in items]
ANIMAL = (15, 16, 17, 18, 19, 20, 21, 22, 23)
runs = [("gt_pad20", items, gt_boxes, {}), ("gt_pad20_square", items, gt_boxes, dict(square=True)), ("gt_pad10", items, gt_boxes, dict(pad=0.1)), ("gt_pad40", items, gt_boxes, dict(pad=0.4)),
        ("gt_pad20_raw", raw, gt_boxes, {}),
        ("gt_pad20_grey", items, gt_boxes, dict(prep="grey")), ("gt_pad20_clahe", items, gt_boxes, dict(prep="clahe")), ("gt_pad20_gamma1.5", items, gt_boxes, dict(prep="gamma1.5")),
        ("gt_pad20_blur", items, gt_boxes, dict(prep="blur")), ("gt_pad20_sharpen", items, gt_boxes, dict(prep="sharpen")), ("gt_pad20_flipTTA", items, gt_boxes, dict(flip=True)),
        ("gt_pad20_imgsz480", items, gt_boxes, dict(imgsz=480)),
        ("self_pose_box_pad20", items, self_boxes, {})]
for key in ("yolo11m_masked_640", "yolo26m_masked_640", "yolo11x_masked_640", "yolo11m_raw_640", "yolo26m_raw_640"):
    if key in BOX:
        its = raw if "_raw_" in key else items
        runs.append((f"coco_{key}_horse@0.25", its, det_boxes(key), {}))
        runs.append((f"coco_{key}_animal@0.1", its, det_boxes(key, ANIMAL, 0.1), {}))
        if "_raw_" in key: runs.append((f"coco_{key}_animal@0.1_cropFromMasked", items, det_boxes(key, ANIMAL, 0.1), {}))
for name, its, boxes, kw in runs:
    rec(name, its, topdown(its, boxes, **kw))
json.dump(R, open(f"{OUT}/e3_topdown.json", "w"), indent=1)
