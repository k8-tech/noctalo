"""Shared helpers for NOCTALO-22 experiments. Metric logic copied from ws/scripts/eval_v1.py:
found = best-scoring detection with IoU>=0.3 to GT box (at given conf); PCK@0.1 of GT bbox diagonal over v>0 points;
points of a missed horse count as misses (same as eval_v1)."""
import os, glob, math, collections
import numpy as np, cv2
WS = "/home/user/ws"
REAL = f"{WS}/datasets/noctalo22"; SYN = f"{WS}/datasets/noctalo22_v1"; RAW = f"{WS}/real/images/val"
POSE_W = f"{WS}/runs/pose_v1/train/weights/best.pt"
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
GROUPS = dict(head=["l_eye","r_eye","nose","neck","l_ear","r_ear"], body=["withers","croup","tail_base","tail_tip","l_shoulder","r_shoulder"],
              front_legs=["l_carpus","l_front_hoof","r_carpus","r_front_hoof"], hind_legs=["l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof"])
FLIP = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13, 18, 17, 19, 20, 21]

def group_of(p):
    b = os.path.basename(p); return "wyze" if "wyze" in b else "night" if "night" in b else "day"

def gt_of(img, lab):
    if not os.path.exists(lab): return None
    t = open(lab).read().split()
    if len(t) < 71: return None
    h, w = cv2.imread(img).shape[:2]; v = np.array(t[1:], float); box = v[:4] * [w, h, w, h]; kp = v[4:].reshape(22, 3).copy(); kp[:, 0] *= w; kp[:, 1] *= h
    return dict(box=np.array([box[0] - box[2] / 2, box[1] - box[3] / 2, box[0] + box[2] / 2, box[1] + box[3] / 2]), kp=kp, diag=math.hypot(box[2], box[3]), w=w, h=h)

def real_items(raw=False):
    """all 85 real frames: dict(img, group, gt or None). raw=True -> unmasked copy from ws/real/images/val (same geometry)."""
    out = []
    for i in sorted(glob.glob(f"{REAL}/images/val/*.jpg")):
        b = os.path.basename(i); g = gt_of(i, f"{REAL}/labels/val/{b[:-4]}.txt")
        out.append(dict(img=f"{RAW}/{b}" if raw else i, name=b, group=group_of(i), gt=g))
    return out

def syn_items(seq=False):
    if seq:
        imgs = sorted(glob.glob(f"{SYN}/test_sequences/seq_*/images/*.jpg")); labs = [f.replace("/images/", "/labels/")[:-4] + ".txt" for f in imgs]
    else:
        imgs = sorted(glob.glob(f"{SYN}/images/val/*.jpg")); labs = [f"{SYN}/labels/val/{os.path.basename(i)[:-4]}.txt" for i in imgs]
    return [dict(img=i, name=os.path.basename(i), group="syn", gt=gt_of(i, l)) for i, l in zip(imgs, labs)]

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

def score(items, preds, require_found=True):
    """preds: list aligned with items of (box xyxy, kp[22,3], score) or None. Returns per group + ALL report (eval_v1 format)."""
    res = collections.defaultdict(lambda: dict(n=0, found=0, hit=collections.Counter(), tot=collections.Counter(), err=[]))
    for it, p in zip(items, preds):
        gt = it["gt"]
        if gt is None: continue
        for key in (it["group"], "ALL"):
            r = res[key]; r["n"] += 1
            ok = p is not None and (not require_found or iou(p[0], gt["box"]) >= 0.3)
            if p is not None and iou(p[0], gt["box"]) >= 0.3: r["found"] += 1
            for j, k in enumerate(KPT):
                if gt["kp"][j, 2] == 0: continue
                gn = [g for g, ks in GROUPS.items() if k in ks][0]; r["tot"][gn] += 1
                if not ok: continue
                d = float(np.hypot(*(p[1][j, :2] - gt["kp"][j, :2]))); r["err"].append(d / gt["diag"]); r["hit"][gn] += d <= 0.1 * gt["diag"]
    rep = {}
    for key, r in res.items():
        allh = sum(r["hit"].values()); allt = sum(r["tot"].values())
        rep[key] = dict(images=r["n"], found=r["found"], found_rate=round(r["found"] / max(r["n"], 1), 3), pck10_all=round(allh / max(allt, 1), 3),
                        pck10={gn: round(r["hit"][gn] / max(r["tot"][gn], 1), 3) for gn in GROUPS},
                        mean_err_diag_found=round(float(np.mean(r["err"])), 3) if r["err"] else None)
    return rep

def best_det(r, gt_hint=None):
    if r.boxes is None or len(r.boxes) == 0: return None
    j = int(r.boxes.conf.argmax())
    kp = r.keypoints.data[j].cpu().numpy() if r.keypoints is not None else None
    return (r.boxes.xyxy[j].cpu().numpy(), kp, float(r.boxes.conf[j]))

def short(rep):
    return {k: (v["found_rate"], v["pck10_all"]) for k, v in rep.items()}

# ---------- preprocessing ----------
def pp(img, name):
    if name in (None, "none"): return img
    if name == "grey":
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if name.startswith("clahe"):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB); c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)); lab[..., 0] = c.apply(lab[..., 0]); return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if name.startswith("gamma"):
        g = float(name[5:]); lut = np.array([((i / 255.0) ** (1.0 / g)) * 255 for i in range(256)], np.uint8); return cv2.LUT(img, lut)
    if name == "sharpen":
        bl = cv2.GaussianBlur(img, (0, 0), 2); return cv2.addWeighted(img, 1.6, bl, -0.6, 0)
    if name == "blur":
        return cv2.GaussianBlur(img, (0, 0), 1.2)
    if name == "grey_clahe":
        return pp(pp(img, "grey"), "clahe")
    raise ValueError(name)
