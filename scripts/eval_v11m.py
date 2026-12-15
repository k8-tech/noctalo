"""Evaluation for pose_v11m against older models: python scripts/eval_v11m.py <out_dir> name=weights [name=weights ...] [--train-val name]
Sets (each skipped when missing):
  syn_v11m_val     held-out v0.11m motion series (datasets/noctalo22_v11m/images/val_iid: camera positions and coats not in train)
  syn_v11m_legs    slice of syn_v11m_val: frames where a GT hoof moved > 5 px (1920-px frame units) vs the previous frame (meta legs_moving)
  syn_v10s_val     held-out v0.10s series (datasets/noctalo22_v10s/images/val_iid), for reference
  test100_std      the 100-frame v0.10 test set (out/v10_test100/packed), standing frames only
  real             datasets/noctalo22/images/val (85 real CCTV frames, 76 with a horse): day / night / wyze
  train_v11m       (only for the model named by --train-val) the v0.11m train split, to see over-fitting
Metrics per set: Ultralytics box / pose mAP (syn val, real, train), found rate (best box IoU >= 0.3 at conf >= 0.25), PCK@0.05 / @0.1 / @0.2 of the GT
box diagonal (all points with v > 0; missed horses count as misses), PCK@0.1 per point group, per-hoof PCK@0.05 / @0.1, mean error / diagonal,
leg spread ratio = std of predicted hoof positions (box-normalised) / std of GT hoof positions over the set (about 0 = legs collapsed to one pose),
and two "mean training pose" baselines: the mean box-normalised key point layout of the v0.10s / v0.11m train labels placed in the GT box
(an oracle box; a model whose legs are no better than this baseline has learned a mean leg pose).
Also: jitter on the val series, prediction overlay contact sheets (GT thin green, prediction red) for 2 val series per model.
Writes <out_dir>/eval.json and <out_dir>/METRICS.md."""
import os, sys, glob, json, math, collections
import numpy as np, cv2
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from ultralytics import YOLO
a = sys.argv[1:]; TRV = None
if "--train-val" in a: j = a.index("--train-val"); TRV = a[j + 1]; del a[j:j + 2]
OUT = a[0]; MODELS = [x.split("=", 1) for x in a[1:]]; DEV = "mps"; IMGSZ = 640
os.makedirs(OUT, exist_ok=True)
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
GROUPS = dict(head=["l_eye","r_eye","nose","neck","l_ear","r_ear"], body=["withers","croup","tail_base","tail_tip","l_shoulder","r_shoulder"],
              front_legs=["l_carpus","l_front_hoof","r_carpus","r_front_hoof"], hind_legs=["l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof"])
HOOF = ["l_front_hoof", "r_front_hoof", "l_hind_hoof", "r_hind_hoof"]; HI = [KPT.index(k) for k in HOOF]
SK = [(2,0),(2,1),(0,1),(0,17),(1,18),(17,3),(18,3),(2,3),(3,19),(19,20),(20,4),(4,21),(19,5),(5,6),(6,7),(19,8),(8,9),(9,10),(20,11),(11,12),(12,13),(20,14),(14,15),(15,16)]
CFG = open("configs/noctalo22-pose.yaml").read().split("names:", 1)[1]

def gt_of(img, lab):
    if not os.path.exists(lab): return None
    t = open(lab).read().split()
    if len(t) < 71: return None
    h, w = cv2.imread(img).shape[:2]; v = np.array(t[1:71], float); box = v[:4] * [w, h, w, h]; kp = v[4:].reshape(22, 3).copy(); kp[:, 0] *= w; kp[:, 1] *= h
    return dict(box=np.array([box[0] - box[2] / 2, box[1] - box[3] / 2, box[0] + box[2] / 2, box[1] + box[3] / 2]), kp=kp, diag=math.hypot(box[2], box[3]))

def labs_of(imgs): return [i.replace("/images/", "/labels/")[:-4] + ".txt" for i in imgs]

def mean_pose(label_dir):
    """Mean box-normalised (x, y) of each key point over the visible labels of a train split."""
    acc = np.zeros((22, 2)); n = np.zeros(22)
    for f in glob.glob(f"{label_dir}/*.txt"):
        t = open(f).read().split()
        if len(t) < 71: continue
        v = np.array(t[1:71], float); cx, cy, w, h = v[:4]; kp = v[4:].reshape(22, 3)
        for j in range(22):
            if kp[j, 2] > 0: acc[j] += ((kp[j, 0] - (cx - w / 2)) / w, (kp[j, 1] - (cy - h / 2)) / h); n[j] += 1
    return acc / np.maximum(n, 1)[:, None]

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

def predict(model, imgs, conf=0.25):
    out = []
    for i in range(0, len(imgs), 16):
        for r in model.predict(imgs[i:i + 16], imgsz=IMGSZ, conf=conf, device=DEV, verbose=False):
            if r.boxes is None or len(r.boxes) == 0: out.append(None); continue
            j = int(r.boxes.conf.argmax()); out.append((r.boxes.xyxy[j].cpu().numpy(), r.keypoints.data[j].cpu().numpy(), float(r.boxes.conf[j])))
    return out

def score(imgs, P, groups):
    """P: list of predictions (box, kp, conf) or None; a baseline passes ("oracle", kp) tuples (always found)."""
    labs = labs_of(imgs); res = collections.defaultdict(lambda: dict(n=0, found=0, h05=0, h10=0, h20=0, T=0, grp=collections.Counter(), grpT=collections.Counter(),
                                                                       hoof05=collections.Counter(), hoof10=collections.Counter(), hoofT=collections.Counter(), err=[], pn=[], gn=[]))
    for img, lab, g, p in zip(imgs, labs, groups, P):
        gt = gt_of(img, lab)
        if gt is None: continue
        for key in ((g, "ALL") if g != "ALL" else ("ALL",)):
            r = res[key]; r["n"] += 1
            found = p is not None and (p[0] is None or iou(p[0], gt["box"]) >= 0.3); r["found"] += int(found)
            bx = gt["box"]; bw, bh = max(bx[2] - bx[0], 1), max(bx[3] - bx[1], 1)
            for j, k in enumerate(KPT):
                if gt["kp"][j, 2] == 0: continue
                gn = next(n for n, ks in GROUPS.items() if k in ks); r["T"] += 1; r["grpT"][gn] += 1
                if k in HOOF: r["hoofT"][k] += 1
                if not found: continue
                d = float(np.hypot(*(p[1][j, :2] - gt["kp"][j, :2]))) / gt["diag"]; r["err"].append(d)
                r["h05"] += d <= 0.05; r["h10"] += d <= 0.1; r["h20"] += d <= 0.2; r["grp"][gn] += d <= 0.1
                if k in HOOF:
                    r["hoof05"][k] += d <= 0.05; r["hoof10"][k] += d <= 0.1
                    r["pn"].append(((p[1][j, 0] - bx[0]) / bw, (p[1][j, 1] - bx[1]) / bh, HOOF.index(k))); r["gn"].append(((gt["kp"][j, 0] - bx[0]) / bw, (gt["kp"][j, 1] - bx[1]) / bh, HOOF.index(k)))
    rep = {}
    for key, r in sorted(res.items()):
        T = max(r["T"], 1); spread = None
        if len(r["pn"]) > 8:
            pn, gn = np.array(r["pn"]), np.array(r["gn"]); rr = []
            for h in range(4):
                m = gn[:, 2] == h
                if m.sum() > 4 and gn[m, :2].std(axis=0).sum() > 1e-6: rr.append(pn[m, :2].std(axis=0).sum() / gn[m, :2].std(axis=0).sum())
            spread = round(float(np.mean(rr)), 3) if rr else None
        rep[key] = dict(images=r["n"], found=r["found"], pck05=round(r["h05"] / T, 3), pck10=round(r["h10"] / T, 3), pck20=round(r["h20"] / T, 3),
                        pck10_group={g: round(r["grp"][g] / max(r["grpT"][g], 1), 3) for g in GROUPS},
                        hoof_pck05={k: round(r["hoof05"][k] / max(r["hoofT"][k], 1), 3) for k in HOOF},
                        hoof_pck10={k: round(r["hoof10"][k] / max(r["hoofT"][k], 1), 3) for k in HOOF},
                        hoof_pck10_mean=round(sum(r["hoof10"].values()) / max(sum(r["hoofT"].values()), 1), 3),
                        hoof_pck05_mean=round(sum(r["hoof05"].values()) / max(sum(r["hoofT"].values()), 1), 3),
                        mean_err_diag=round(float(np.mean(r["err"])), 4) if r["err"] else None, leg_spread_ratio=spread)
    return rep

def baseline_preds(imgs, MP):
    out = []
    for img, lab in zip(imgs, labs_of(imgs)):
        gt = gt_of(img, lab)
        if gt is None: out.append(None); continue
        b = gt["box"]; kp = np.zeros((22, 3)); kp[:, 0] = b[0] + MP[:, 0] * (b[2] - b[0]); kp[:, 1] = b[1] + MP[:, 1] * (b[3] - b[1]); kp[:, 2] = 1
        out.append((None, kp, 1.0))
    return out

def ultra_val(model, img_dir, name, odir):
    yp = f"{odir}/{name}.yaml"; root = os.path.abspath(os.path.dirname(os.path.dirname(img_dir))); sp = os.path.basename(img_dir)
    open(yp, "w").write(f"path: {root}\ntrain: images/{sp}\nval: images/{sp}\n\nnames:" + CFG)
    m = model.val(data=yp, imgsz=IMGSZ, device=DEV, split="val", batch=16, plots=False, verbose=False, project=os.path.abspath(odir), name=name, exist_ok=True)
    return dict(box_map50=round(float(m.box.map50), 4), box_map50_95=round(float(m.box.map), 4), pose_map50=round(float(m.pose.map50), 4), pose_map50_95=round(float(m.pose.map), 4))

def sheet(imgs, P, path, cols=8, w=320):
    tiles = []
    for img, lab, p in zip(imgs, labs_of(imgs), P):
        im = cv2.imread(img); gt = gt_of(img, lab)
        if gt is not None:
            k = gt["kp"]
            for u, v in SK:
                if k[u, 2] and k[v, 2]: cv2.line(im, tuple(k[u, :2].astype(int)), tuple(k[v, :2].astype(int)), (0, 200, 0), 1)
        if p is not None:
            k = p[1]
            for u, v in SK:
                if k[u, 2] > 0.3 and k[v, 2] > 0.3: cv2.line(im, tuple(k[u, :2].astype(int)), tuple(k[v, :2].astype(int)), (0, 0, 255), 2)
            for j in HI:
                if k[j, 2] > 0.3: cv2.circle(im, tuple(k[j, :2].astype(int)), 4, (0, 255, 255), -1)
        cv2.putText(im, os.path.basename(img)[:-4], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        h, ww = im.shape[:2]; tiles.append(cv2.resize(im, (w, int(h * w / ww))))
    if not tiles: return
    th = max(t.shape[0] for t in tiles); rows = (len(tiles) + cols - 1) // cols; S = np.zeros((rows * th, cols * w, 3), np.uint8)
    for i, t in enumerate(tiles): S[(i // cols) * th:(i // cols) * th + t.shape[0], (i % cols) * w:(i % cols + 1) * w] = t
    cv2.imwrite(path, S, [cv2.IMWRITE_JPEG_QUALITY, 85])

# ---------------------------------------------------------------- sets
SETS = {}
# v0.11m2: NOCTA_EVAL_D=datasets/noctalo22_v11m2 scores the rigid-leg val instead of the v0.11m val
D11 = os.environ.get("NOCTA_EVAL_D", "datasets/noctalo22_v11m"); meta11 = {m["image"]: m for m in json.load(open(f"{D11}/meta.json"))} if os.path.exists(f"{D11}/meta.json") else {}
v = sorted(glob.glob(f"{D11}/images/val_iid/*.jpg"))
if v:
    SETS["syn_v11m_val"] = (v, [os.path.basename(i).split("_f")[0] for i in v])
    lm = [i for i in v if meta11.get(os.path.basename(i)[:-4], {}).get("legs_moving")]
    SETS["syn_v11m_legs"] = (lm, ["ALL"] * len(lm))
    SETS["syn_v11m_val_by_activity"] = (v, [meta11.get(os.path.basename(i)[:-4], {}).get("activity", "?") for i in v])
    SETS["syn_v11m_val_daynight"] = (v, ["night" if meta11.get(os.path.basename(i)[:-4], {}).get("night") else "day" for i in v])
v10 = sorted(glob.glob("datasets/noctalo22_v10s/images/val_iid/*.jpg"))
if v10: SETS["syn_v10s_val"] = (v10, ["ALL"] * len(v10))
T = "out/v10_test100/packed"; ti = sorted(glob.glob(f"{T}/images/*/*.jpg"))
if ti:
    tm = {m["image"]: m for m in json.load(open(f"{T}/meta.json"))}
    std = [i for i in ti if not (tm.get(os.path.basename(i)[:-4], {}).get("lying_sub") or tm.get(os.path.basename(i)[:-4], {}).get("behaviour") == "lying")]
    SETS["test100_std"] = (std, ["ALL"] * len(std))
ri = sorted(glob.glob("datasets/noctalo22/images/val/*.jpg"))
if ri: SETS["real"] = (ri, [("wyze" if "wyze" in os.path.basename(i) else "night" if "night" in os.path.basename(i) else "day") for i in ri])
BASE = {"mean_pose_v10s_train": mean_pose("datasets/noctalo22_v10s/labels/train"), "mean_pose_v11m_train": mean_pose(f"{D11}/labels/train")}
R = dict(sets={k: len(v[0]) for k, v in SETS.items()}, models={}, baselines={})
for bn, MP in BASE.items():
    if not np.isfinite(MP).all() or MP.sum() == 0: continue
    R["baselines"][bn] = {s: score(imgs, baseline_preds(imgs, MP), grp) for s, (imgs, grp) in SETS.items() if imgs}
for name, W in MODELS:
    model = YOLO(W); od = f"{OUT}/{name}"; os.makedirs(od, exist_ok=True); r = dict(weights=os.path.abspath(W)); cache = {}
    for s, (imgs, grp) in SETS.items():
        if not imgs: continue
        key = tuple(imgs)
        if key not in cache: cache[key] = predict(model, imgs)
        r[s] = score(imgs, cache[key], grp)
    if v: r["syn_v11m_val"]["ultralytics"] = ultra_val(model, f"{D11}/images/val_iid", "syn_v11m_val", od)
    if ri: r["real"]["ultralytics"] = ultra_val(model, "datasets/noctalo22/images/val", "real_val", od)
    if v:                                                                 # jitter on the val series + overlay sheets of 2 series
        P = cache[tuple(v)]; sg = SETS["syn_v11m_val"][1]; jit = {}
        for k_, sid in enumerate(sorted(set(sg))):
            idx = [i for i, g in enumerate(sg) if g == sid]; steps = []; raw = []
            for i1, i2 in zip(idx, idx[1:]):
                ga, gb = gt_of(v[i1], labs_of([v[i1]])[0]), gt_of(v[i2], labs_of([v[i2]])[0])
                if ga is None or gb is None or P[i1] is None or P[i2] is None: continue
                for j in range(22):
                    if ga["kp"][j, 2] and gb["kp"][j, 2]:
                        dp = P[i2][1][j, :2] - P[i1][1][j, :2]; dg = gb["kp"][j, :2] - ga["kp"][j, :2]; steps.append(float(np.hypot(*(dp - dg)))); raw.append(float(np.hypot(*dg)))
            jit[sid] = dict(jitter_px_mean=round(float(np.mean(steps)), 2) if steps else None, true_step_px_mean=round(float(np.mean(raw)), 2) if raw else None)
            if k_ < 2: sheet([v[i] for i in idx], [P[i] for i in idx], f"{od}/pred_sheet_{sid}.jpg")
        r["syn_v11m_val"]["jitter"] = jit
    if TRV == name:
        tr = sorted(glob.glob(f"{D11}/images/train/*.jpg")); r["train_v11m"] = score(tr, predict(model, tr), ["ALL"] * len(tr))
        r["train_v11m"]["ultralytics"] = ultra_val(model, f"{D11}/images/train", "train_v11m", od)
    R["models"][name] = r
    json.dump(R, open(f"{OUT}/eval.json", "w"), indent=1, default=float)
json.dump(R, open(f"{OUT}/eval.json", "w"), indent=1, default=float)
# ---------------------------------------------------------------- METRICS.md
L = ["# Metrics: " + " vs ".join(n for n, _ in MODELS), "", "found = best box IoU >= 0.3 at conf 0.25; PCK of the GT box diagonal over all points with v > 0 "
     "(missed horses count as misses); hoof PCK = the four hoof points; leg spread = std of predicted / GT hoof positions in the box (1 = as varied as the truth, "
     "0 = one fixed leg pose). Baselines: the mean train pose (v0.10s or v0.11m train labels) put in the GT box (oracle box, always found).", "",
     "| set | group | model | found | PCK@0.05 | PCK@0.1 | PCK@0.2 | head | body | front legs | hind legs | hoof PCK@0.05 | hoof PCK@0.1 | leg spread |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
def row(s, g, n, x):
    p = x["pck10_group"]; return f"| {s} | {g} | {n} | {x['found']}/{x['images']} | {x['pck05']:.3f} | {x['pck10']:.3f} | {x['pck20']:.3f} | {p['head']:.3f} | {p['body']:.3f} | {p['front_legs']:.3f} | {p['hind_legs']:.3f} | {x['hoof_pck05_mean']:.3f} | {x['hoof_pck10_mean']:.3f} | {x['leg_spread_ratio'] if x['leg_spread_ratio'] is not None else 'n/a'} |"
for s in list(SETS) + ["train_v11m"]:
    groups = sorted({g for n_, r in R["models"].items() if s in r for g in r[s] if g not in ("ultralytics", "jitter")}, key=lambda g: (g != "ALL", g))
    for g in groups:
        if s == "syn_v11m_val" and g != "ALL": continue
        for n_, r in R["models"].items():
            if s in r and g in r[s]: L.append(row(s, g, n_, r[s][g]))
        for bn, b in R["baselines"].items():
            if s in b and g in b[s] and g == "ALL": L.append(row(s, g, bn, b[s][g]))
L += ["", "## Ultralytics mAP", "", "| set | model | box mAP50 | pose mAP50 | pose mAP50-95 |", "|---|---|---|---|---|"]
for s in ("syn_v11m_val", "real", "train_v11m"):
    for n_, r in R["models"].items():
        u = r.get(s, {}).get("ultralytics")
        if u: L.append(f"| {s} | {n_} | {u['box_map50']:.3f} | {u['pose_map50']:.3f} | {u['pose_map50_95']:.3f} |")
L += ["", "## Per-hoof PCK@0.1 (syn_v11m_legs / real ALL)", "", "| model | set | " + " | ".join(HOOF) + " |", "|---|---|" + "---|" * 4]
for n_, r in list(R["models"].items()) + [(k, v_) for k, v_ in R["baselines"].items()]:
    for s in ("syn_v11m_legs", "real"):
        if s in r and "ALL" in r[s]: L.append(f"| {n_} | {s} | " + " | ".join(f"{r[s]['ALL']['hoof_pck10'][k]:.3f}" for k in HOOF) + " |")
L += ["", "## Jitter on the v0.11m val series (px between neighbouring frames, lower is better)", "", "| series | " + " | ".join(n for n, _ in MODELS) + " | true step |", "|---|" + "---|" * (len(MODELS) + 1)]
for sid in sorted(set(SETS.get("syn_v11m_val", ([], []))[1])):
    js = [R["models"][n].get("syn_v11m_val", {}).get("jitter", {}).get(sid, {}) for n, _ in MODELS]
    L.append(f"| {sid} | " + " | ".join(str(j.get("jitter_px_mean")) for j in js) + f" | {js[0].get('true_step_px_mean')} |")
open(f"{OUT}/METRICS.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
