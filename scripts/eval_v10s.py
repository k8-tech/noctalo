"""Evaluation for the v0.10 series model: python scripts/eval_v10s.py <weights> <out_dir> [device=mps] [imgsz=640]
Sets (each skipped when missing):
  1) syn_series_val  : held-out whole series of the v0.10 series dataset (datasets/noctalo22_v10s/images/val_iid), per series + jitter
  2) syn_test100_std : the 100-frame v0.10 test set (out/v10_test100/packed, all splits), standing / walking frames only, and all frames
  3) real            : datasets/noctalo22/images/val (85 real CCTV frames, 76 with a horse), groups day / night / wyze
Metrics: Ultralytics box / pose mAP (sets 1, 3), found rate (best box IoU >= 0.3 at conf >= 0.25), PCK@0.1 and PCK@0.2 of the GT box
diagonal per point group, mean error / diagonal, 5 worst points in px, and on series the jitter (|step of prediction - step of truth| between
neighbouring frames, px). Writes eval.json and pred_<series>.mp4 previews for the val series."""
import os, sys, glob, json, math, collections
import numpy as np, cv2
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from ultralytics import YOLO
W, OUT = sys.argv[1], sys.argv[2]; DEV = sys.argv[3] if len(sys.argv) > 3 else "mps"; IMGSZ = int(sys.argv[4]) if len(sys.argv) > 4 else 640
os.makedirs(OUT, exist_ok=True)
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
GROUPS = dict(head=["l_eye","r_eye","nose","neck","l_ear","r_ear"], body=["withers","croup","tail_base","tail_tip","l_shoulder","r_shoulder"],
              front_legs=["l_carpus","l_front_hoof","r_carpus","r_front_hoof"], hind_legs=["l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof"])
SK = [(2,0),(2,1),(0,1),(0,17),(1,18),(17,3),(18,3),(2,3),(3,19),(19,20),(20,4),(4,21),(19,5),(5,6),(6,7),(19,8),(8,9),(9,10),(20,11),(11,12),(12,13),(20,14),(14,15),(15,16)]
model = YOLO(W)
CFG = open("configs/noctalo22-pose.yaml").read().split("names:", 1)[1]

def gt_of(img, lab):
    if not os.path.exists(lab): return None
    t = open(lab).read().split()
    if len(t) < 71: return None
    h, w = cv2.imread(img).shape[:2]; v = np.array(t[1:71], float); box = v[:4] * [w, h, w, h]; kp = v[4:].reshape(22, 3).copy(); kp[:, 0] *= w; kp[:, 1] *= h
    return dict(box=np.array([box[0] - box[2] / 2, box[1] - box[3] / 2, box[0] + box[2] / 2, box[1] + box[3] / 2]), kp=kp, diag=math.hypot(box[2], box[3]))

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

def predict(imgs, conf=0.25):
    out = []
    for i in range(0, len(imgs), 16):
        for r in model.predict(imgs[i:i + 16], imgsz=IMGSZ, conf=conf, device=DEV, verbose=False):
            if r.boxes is None or len(r.boxes) == 0: out.append(None); continue
            j = int(r.boxes.conf.argmax()); out.append((r.boxes.xyxy[j].cpu().numpy(), r.keypoints.data[j].cpu().numpy(), float(r.boxes.conf[j])))
    return out

def score(imgs, labs, groups, P=None):
    P = P if P is not None else predict(imgs)
    res = collections.defaultdict(lambda: dict(n=0, found=0, hit=collections.Counter(), hit2=collections.Counter(), tot=collections.Counter(), err=[], per_kpt=collections.defaultdict(list)))
    for img, lab, g, p in zip(imgs, labs, groups, P):
        gt = gt_of(img, lab)
        if gt is None: continue
        for key in (g, "ALL") if g != "ALL" else ("ALL",):
            r = res[key]; r["n"] += 1
            found = p is not None and iou(p[0], gt["box"]) >= 0.3
            r["found"] += int(found)
            for j, k in enumerate(KPT):
                if gt["kp"][j, 2] == 0: continue
                gn = next(n for n, ks in GROUPS.items() if k in ks); r["tot"][gn] += 1
                if not found: continue
                d = float(np.hypot(*(p[1][j, :2] - gt["kp"][j, :2]))); r["err"].append(d / gt["diag"]); r["per_kpt"][k].append(d)
                r["hit"][gn] += int(d <= 0.1 * gt["diag"]); r["hit2"][gn] += int(d <= 0.2 * gt["diag"])
    rep = {}
    for key, r in sorted(res.items()):
        T = max(sum(r["tot"].values()), 1)
        rep[key] = dict(images=r["n"], found=r["found"], found_rate=round(r["found"] / max(r["n"], 1), 3),
                        pck10_all=round(sum(r["hit"].values()) / T, 3), pck20_all=round(sum(r["hit2"].values()) / T, 3),
                        pck10={gn: round(r["hit"][gn] / max(r["tot"][gn], 1), 3) for gn in GROUPS},
                        mean_err_diag=round(float(np.mean(r["err"])), 3) if r["err"] else None,
                        worst_kpt_px={k: round(float(np.mean(v)), 1) for k, v in sorted(r["per_kpt"].items(), key=lambda kv: -np.mean(kv[1]))[:5]})
    return rep

def ultra_val(img_dir, name):
    """Ultralytics mAP on a folder (labels next to it in ../../labels/<split>)."""
    yp = f"{OUT}/{name}.yaml"; root = os.path.abspath(os.path.dirname(os.path.dirname(img_dir))); sp = os.path.basename(img_dir)
    open(yp, "w").write(f"path: {root}\ntrain: images/{sp}\nval: images/{sp}\n\nnames:" + CFG)
    m = model.val(data=yp, imgsz=IMGSZ, device=DEV, split="val", batch=16, plots=False, verbose=False, project=os.path.abspath(OUT), name=name, exist_ok=True)
    return dict(box_map50=round(float(m.box.map50), 4), box_map50_95=round(float(m.box.map), 4), pose_map50=round(float(m.pose.map50), 4), pose_map50_95=round(float(m.pose.map), 4))

def labs_of(imgs): return [i.replace("/images/", "/labels/")[:-4] + ".txt" for i in imgs]

R = dict(weights=os.path.abspath(W), imgsz=IMGSZ)
# 1) held-out synthetic series
D = "datasets/noctalo22_v10s"
vimgs = sorted(glob.glob(f"{D}/images/val_iid/*.jpg"))
if vimgs:
    vlabs = labs_of(vimgs); sg = [os.path.basename(i).split("_f")[0] for i in vimgs]
    meta = {m["image"]: m for m in json.load(open(f"{D}/meta.json"))} if os.path.exists(f"{D}/meta.json") else {}
    P = predict(vimgs)
    beh = [meta.get(os.path.basename(i)[:-4], {}).get("behaviour", "?") for i in vimgs]
    dn = ["night" if meta.get(os.path.basename(i)[:-4], {}).get("night") else "day" for i in vimgs]
    R["syn_series_val"] = dict(ultralytics=ultra_val(f"{D}/images/val_iid", "syn_series_val"), per_series=score(vimgs, vlabs, sg, P),
                               per_behaviour=score(vimgs, vlabs, beh, P), day_night=score(vimgs, vlabs, dn, P))
    jit = {}
    for sid in sorted(set(sg)):
        idx = [i for i, g in enumerate(sg) if g == sid]; steps = []; raw = []
        for a, b in zip(idx, idx[1:]):
            ga, gb = gt_of(vimgs[a], vlabs[a]), gt_of(vimgs[b], vlabs[b]); pa, pb = P[a], P[b]
            if ga is None or gb is None or pa is None or pb is None: continue
            for j in range(22):
                if ga["kp"][j, 2] and gb["kp"][j, 2]:
                    dp = pb[1][j, :2] - pa[1][j, :2]; dg = gb["kp"][j, :2] - ga["kp"][j, :2]; steps.append(float(np.hypot(*(dp - dg)))); raw.append(float(np.hypot(*dg)))
        jit[sid] = dict(point_pairs=len(steps), jitter_px_mean=round(float(np.mean(steps)), 2) if steps else None,
                        jitter_px_p90=round(float(np.percentile(steps, 90)), 2) if steps else None, true_step_px_mean=round(float(np.mean(raw)), 2) if raw else None)
    R["syn_series_val"]["jitter"] = jit
    for sid in sorted(set(sg)):
        fs = [vimgs[i] for i, g in enumerate(sg) if g == sid]; preds = predict(fs, conf=0.1); vw = None
        for f, p in zip(fs, preds):
            im = cv2.imread(f)
            if p is not None:
                b = p[0].astype(int); cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 2); k = p[1]
                for a, c in SK:
                    if k[a, 2] > 0.3 and k[c, 2] > 0.3: cv2.line(im, tuple(k[a, :2].astype(int)), tuple(k[c, :2].astype(int)), (0, 255, 255), 2)
                for j in range(22):
                    if k[j, 2] > 0.3: cv2.circle(im, tuple(k[j, :2].astype(int)), 5, (0, 0, 255), -1)
                cv2.putText(im, f"{sid} conf {p[2]:.2f}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            h, w = im.shape[:2]; im = cv2.resize(im, (w // 2, h // 2)) if w > 1300 else im; h, w = im.shape[:2]
            if vw is None: vw = cv2.VideoWriter(f"{OUT}/pred_{sid}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5, (w - w % 2, h - h % 2))
            vw.write(im[:h - h % 2, :w - w % 2])
        if vw: vw.release()
# 2) the 100-frame v0.10 test set (rendered with other seeds, other poses too)
T = "out/v10_test100/packed"
timgs = sorted(glob.glob(f"{T}/images/*/*.jpg"))
if timgs:
    tm = {m["image"]: m for m in json.load(open(f"{T}/meta.json"))}
    post = ["lying" if tm.get(os.path.basename(i)[:-4], {}).get("lying_sub") or tm.get(os.path.basename(i)[:-4], {}).get("behaviour") == "lying" else "standing" for i in timgs]
    std = [i for i, p in zip(timgs, post) if p == "standing"]
    R["syn_test100"] = dict(standing_only=score(std, labs_of(std), ["ALL"] * len(std)), all_by_posture=score(timgs, labs_of(timgs), post))
# 3) real CCTV frames
rb = "datasets/noctalo22"; rimgs = sorted(glob.glob(f"{rb}/images/val/*.jpg"))
if rimgs:
    grp = [("wyze" if "wyze" in os.path.basename(i) else "night" if "night" in os.path.basename(i) else "day") for i in rimgs]
    R["real"] = dict(ultralytics=ultra_val(f"{rb}/images/val", "real_val"), custom=score(rimgs, labs_of(rimgs), grp))
json.dump(R, open(f"{OUT}/eval.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(R, indent=1, ensure_ascii=False, default=float)[:5000])
