"""Evaluation of a trained model on three sets: python eval_v1.py <weights> <out_dir> [device]
1) synthetic val (100), 2) test series (100 frames, plus jitter between neighbouring frames and preview videos for 3 series),
3) real frames (datasets/noctalo22/images/val: 85 frames, 76 labelled; groups day / night / Wyze and the hand-checked subset if any).
Metrics: ultralytics box / pose mAP, share of horses found (best box IoU >= 0.3 at conf >= 0.25), PCK@0.1 (distance <= 10% of the GT box diagonal) per point group."""
import os, sys, glob, json, math, collections
import numpy as np, cv2
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from ultralytics import YOLO
W, OUT = sys.argv[1], sys.argv[2]; DEV = sys.argv[3] if len(sys.argv) > 3 else "cpu"; os.makedirs(OUT, exist_ok=True)
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
GROUPS = dict(head=["l_eye","r_eye","nose","neck","l_ear","r_ear"], body=["withers","croup","tail_base","tail_tip","l_shoulder","r_shoulder"],
              front_legs=["l_carpus","l_front_hoof","r_carpus","r_front_hoof"], hind_legs=["l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof"])
SK = [(2,0),(2,1),(0,1),(0,17),(1,18),(17,3),(18,3),(2,3),(3,19),(19,20),(20,4),(4,21),(19,5),(5,6),(6,7),(19,8),(8,9),(9,10),(20,11),(11,12),(12,13),(20,14),(14,15),(15,16)]
model = YOLO(W)
def gt_of(img, lab):
    if not os.path.exists(lab): return None
    t = open(lab).read().split()
    if len(t) < 71: return None
    h, w = cv2.imread(img).shape[:2]; v = np.array(t[1:], float); box = v[:4] * [w, h, w, h]; kp = v[4:].reshape(22, 3).copy(); kp[:, 0] *= w; kp[:, 1] *= h
    return dict(box=np.array([box[0] - box[2] / 2, box[1] - box[3] / 2, box[0] + box[2] / 2, box[1] + box[3] / 2]), kp=kp, diag=math.hypot(box[2], box[3]))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
def predict(imgs, conf=0.25):
    """-> list of (box, kp[22,3] with confidences, score) of the best-scoring detection or None per image."""
    out = []
    for i in range(0, len(imgs), 16):
        for r in model.predict(imgs[i:i + 16], imgsz=640, conf=conf, device=DEV, verbose=False):
            if r.boxes is None or len(r.boxes) == 0: out.append(None); continue
            j = int(r.boxes.conf.argmax()); k = r.keypoints.data[j].cpu().numpy(); out.append((r.boxes.xyxy[j].cpu().numpy(), k, float(r.boxes.conf[j])))
    return out
def score(imgs, labs, groups):
    """per group name: images, horses labelled, found, PCK@0.1 per point group and overall, mean error px / box diagonal."""
    P = predict(imgs); res = collections.defaultdict(lambda: dict(n=0, found=0, hit=collections.Counter(), tot=collections.Counter(), err=[], per_kpt=collections.defaultdict(list)))
    for img, lab, g, p in zip(imgs, labs, groups, P):
        gt = gt_of(img, lab)
        if gt is None: continue
        for key in (g, "ALL"):
            r = res[key]; r["n"] += 1
            if p is None or iou(p[0], gt["box"]) < 0.3: 
                for j, k in enumerate(KPT):
                    if gt["kp"][j, 2] > 0:
                        for gn, ks in GROUPS.items():
                            if k in ks: r["tot"][gn] += 1
                continue
            r["found"] += 1
            for j, k in enumerate(KPT):
                if gt["kp"][j, 2] == 0: continue
                d = float(np.hypot(*(p[1][j, :2] - gt["kp"][j, :2]))); r["err"].append(d / gt["diag"]); r["per_kpt"][k].append(d)
                for gn, ks in GROUPS.items():
                    if k in ks: r["tot"][gn] += 1; r["hit"][gn] += d <= 0.1 * gt["diag"]
    rep = {}
    for key, r in res.items():
        allh = sum(r["hit"].values()); allt = sum(r["tot"].values())
        rep[key] = dict(images=r["n"], found=r["found"], found_rate=round(r["found"] / max(r["n"], 1), 3), pck10_all=round(allh / max(allt, 1), 3),
                        pck10={gn: round(r["hit"][gn] / max(r["tot"][gn], 1), 3) for gn in GROUPS}, mean_err_diag=round(float(np.mean(r["err"])) if r["err"] else float("nan"), 3),
                        worst_kpt_px={k: round(float(np.mean(v)), 1) for k, v in sorted(r["per_kpt"].items(), key=lambda kv: -np.mean(kv[1]))[:5]})
    return rep
def ultra_val(yaml_path, name):
    m = model.val(data=yaml_path, imgsz=640, device=DEV, split="val", plots=False, verbose=False, project=OUT, name=name, exist_ok=True)
    return dict(box_map50=round(float(m.box.map50), 4), box_map50_95=round(float(m.box.map), 4), pose_map50=round(float(m.pose.map50), 4), pose_map50_95=round(float(m.pose.map), 4))
R = {}
base = "datasets/noctalo22_v1"; yml = open(f"{base}/data.yaml").read()
# 1) synthetic val
imgs = sorted(glob.glob(f"{base}/images/val/*.jpg")); labs = [f"{base}/labels/val/{os.path.basename(i)[:-4]}.txt" for i in imgs]
R["syn_val"] = dict(ultralytics=ultra_val(f"{base}/data.yaml", "syn_val"), custom=score(imgs, labs, ["syn"] * len(imgs)))
# 2) test series: a temporary dataset with all series frames as val
seqs = sorted(glob.glob(f"{base}/test_sequences/seq_*")); simgs = [f for s in seqs for f in sorted(glob.glob(f"{s}/images/*.jpg"))]; slabs = [f.replace("/images/", "/labels/")[:-4] + ".txt" for f in simgs]
tmp = f"{OUT}/_seq_ds"; os.makedirs(f"{tmp}/images/val", exist_ok=True); os.makedirs(f"{tmp}/labels/val", exist_ok=True)
for f, l in zip(simgs, slabs):
    n = os.path.basename(f); 
    for d, src in (("images", f), ("labels", l)):
        dst = f"{tmp}/{d}/val/{os.path.basename(src)}"
        if not os.path.exists(dst): os.symlink(os.path.abspath(src), dst)
open(f"{tmp}/data.yaml", "w").write(yml.replace(os.path.abspath(base), os.path.abspath(tmp)).replace("train: images/train", "train: images/val"))
sg = [os.path.basename(os.path.dirname(os.path.dirname(f))) for f in simgs]
R["test_sequences"] = dict(ultralytics=ultra_val(f"{tmp}/data.yaml", "seq_val"), custom=score(simgs, slabs, sg))
# jitter: |step of the prediction - step of the truth| per point between neighbouring frames (px), and the raw step of the prediction when the truth is still
jit = {}; P = predict(simgs)
for s in seqs:
    sid = os.path.basename(s); idx = [i for i, g in enumerate(sg) if g == sid]; steps = []; raw = []
    for a, b in zip(idx, idx[1:]):
        ga, gb = gt_of(simgs[a], slabs[a]), gt_of(simgs[b], slabs[b]); pa, pb = P[a], P[b]
        if ga is None or gb is None or pa is None or pb is None: continue
        for j in range(22):
            if ga["kp"][j, 2] and gb["kp"][j, 2]:
                dp = pb[1][j, :2] - pa[1][j, :2]; dg = gb["kp"][j, :2] - ga["kp"][j, :2]; steps.append(float(np.hypot(*(dp - dg)))); raw.append(float(np.hypot(*dp)))
    jit[sid] = dict(pairs_points=len(steps), jitter_px_mean=round(float(np.mean(steps)), 2) if steps else None, jitter_px_p90=round(float(np.percentile(steps, 90)), 2) if steps else None, pred_step_px_mean=round(float(np.mean(raw)), 2) if raw else None)
R["test_sequences"]["jitter"] = jit
# preview videos with the predictions for 3 series
for s in seqs[:3]:
    sid = os.path.basename(s); fs = sorted(glob.glob(f"{s}/images/*.jpg")); preds = predict(fs, conf=0.1); vw = None
    for f, p in zip(fs, preds):
        im = cv2.imread(f); im = cv2.resize(im, (im.shape[1] * 2, im.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
        if p is not None:
            b = (p[0] * 2).astype(int); cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 2); k = p[1]
            for a, c in SK:
                if k[a, 2] > 0.3 and k[c, 2] > 0.3: cv2.line(im, tuple((k[a, :2] * 2).astype(int)), tuple((k[c, :2] * 2).astype(int)), (0, 255, 255), 1)
            for j in range(22):
                if k[j, 2] > 0.3: cv2.circle(im, tuple((k[j, :2] * 2).astype(int)), 4, (0, 0, 255), -1)
            cv2.putText(im, f"conf {p[2]:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
        h, w = im.shape[:2]
        if vw is None: vw = cv2.VideoWriter(f"{OUT}/pred_{sid}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5, (w - w % 2, h - h % 2))
        vw.write(im[:h - h % 2, :w - w % 2])
    vw.release()
# 3) real frames
rb = "datasets/noctalo22"; rimgs = sorted(glob.glob(f"{rb}/images/val/*.jpg")); rlabs = [f"{rb}/labels/val/{os.path.basename(i)[:-4]}.txt" for i in rimgs]
grp = [("wyze" if "wyze" in os.path.basename(i) else "night" if "night" in os.path.basename(i) else "day") for i in rimgs]
ry = open(f"{rb}/../../noctalo22-pose.yaml").read().replace("path: datasets/noctalo22", f"path: {os.path.abspath(rb)}") if False else None
R["real"] = dict(ultralytics=ultra_val(os.path.abspath("datasets/noctalo22_real.yaml"), "real_val") if os.path.exists("datasets/noctalo22_real.yaml") else None, custom=score(rimgs, rlabs, grp))
# worst real frames
json.dump(R, open(f"{OUT}/eval.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False)[:6000])
