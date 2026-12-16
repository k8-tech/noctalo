"""K3 evaluation of the model ladder on the sets of scripts/k3/make_evalsets.py (datasets/k3_eval/*.jsonl).

  python scripts/k3/eval_k3.py [--runs runs/k3] [--out runs/k3_eval] [--device 0|mps|cpu] [--only A_s0 H_real_s1 ...] [--force]

Models: A_s0 = runs/pose_v11m2/train/weights/best.pt (S22, synthetic only; existing, eval only) and every FINISHED run
<runs>/<variant>_s<seed>/ (k3_run.json present, weights/best.pt). The keypoint names of a run come from its variant config
(configs/k3/variant_<X>.yaml -> set). One json per model: <out>/<model>.json (skipped when present, unless --force).

Rules (same as REPORT_v11m2 / scripts/eval_v11m.py): predictions at conf >= 0.25, imgsz 640; an image with ONE GT horse uses
the top-confidence box (found = IoU >= 0.3 with the GT box); images with several GT horses (ext_real_test) match greedily by
IoU >= 0.3. PCK@0.05/0.1/0.2 of the GT box diagonal over GT points with v > 0; a missed horse counts all its points as misses.
Point groups (each = intersection with the points the model predicts):
  C     the 11 common points (configs/schema_common.json)          own   every GT point the model predicts
  core7 nose + 4 hooves + 2 hocks (predicted by EVERY K3 model)   hoof  the 4 hooves
Extra: demo_walk / wyze_clip jitter = mean |frame-to-frame motion of a predicted C point - true motion| / box diagonal
(wyze: no GT, true motion taken as 0, so it is plain prediction jitter on a mostly still horse).
"""
import argparse, glob, json, math, os, re, sys, time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_views  # noqa: E402

SC = build_views.SC
C = SC["sets"]["C11_common"]["names"]; CORE = SC["sets"]["core7"]["names"]
HOOF = ["l_front_hoof", "r_front_hoof", "l_hind_hoof", "r_hind_hoof"]
SETS = ["real_cctv", "ext_real_test", "syn_val", "mu2020_test", "demo_walk", "wyze_clip"]
THR = (0.05, 0.1, 0.2)


def model_list(runs, only):
    out = []
    a = ROOT / "runs/pose_v11m2/train/weights/best.pt"
    if a.exists(): out.append(("A_s0", "A", 0, a, SC["sets"]["S22_current"]["names"]))
    for d in sorted(Path(runs).glob("*_s[0-9]*")):
        m = re.match(r"(.+)_s(\d+)$", d.name)
        if not m or not (d / "k3_run.json").exists() or not (d / "weights/best.pt").exists(): continue
        X, seed = m.group(1), int(m.group(2))
        cfgp = ROOT / f"configs/k3/variant_{X}.yaml"
        if not cfgp.exists(): continue
        names = SC["sets"][build_views.SETKEY[build_views.load_cfg(cfgp)["set"]]]["names"]
        out.append((d.name, X, seed, d / "weights/best.pt", names))
    return [m for m in out if not only or m[0] in only]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def predict(model, imgs, device, conf=0.25, bs=32):
    out = []
    for i in range(0, len(imgs), bs):
        for r in model.predict([str(ROOT / p) for p in imgs[i:i + bs]], imgsz=640, conf=conf, device=device, verbose=False):
            if r.boxes is None or len(r.boxes) == 0: out.append([]); continue
            o = np.argsort(-r.boxes.conf.cpu().numpy())
            out.append([(r.boxes.xyxy[j].cpu().numpy(), r.keypoints.data[j].cpu().numpy(), float(r.boxes.conf[j])) for j in o])
    return out


def match(gts, preds):
    """-> list (per GT instance) of the matched prediction or None."""
    if not gts: return []
    if len(gts) == 1:
        return [preds[0] if preds and iou(preds[0][0], gts[0]["box"]) >= 0.3 else None]
    pairs = sorted(((iou(p[0], g["box"]), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(preds)), reverse=True)
    res, used = [None] * len(gts), set()
    for v, gi, pi in pairs:
        if v < 0.3: break
        if res[gi] is None and pi not in used: res[gi] = preds[pi]; used.add(pi)
    return res


def new_acc(): return dict(inst=0, found=0, **{f"{g}_{k}": 0 for g in ("C", "core7", "own", "hoof") for k in ("T", "05", "10", "20")})


def score_set(rows, P, names):
    groups = {"C": [n for n in C if n in names], "core7": [n for n in CORE if n in names], "own": list(names), "hoof": [n for n in HOOF if n in names]}
    acc = defaultdict(new_acc); seq = defaultdict(list)
    for row, preds in zip(rows, P):
        if row.get("unlabelled"):
            seq[row["group"]].append((None, preds[0] if preds else None)); continue
        ms = match(row["instances"], preds)
        for g_inst, p in zip(row["instances"], ms):
            b = g_inst["box"]; diag = math.hypot(b[2] - b[0], b[3] - b[1])
            for key in ("ALL", row["group"]):
                a = acc[key]; a["inst"] += 1; a["found"] += int(p is not None)
                for gname, pts in groups.items():
                    for n in pts:
                        gt = g_inst["kp"].get(n)
                        if gt is None or gt[2] <= 0: continue
                        a[f"{gname}_T"] += 1
                        if p is None: continue
                        j = names.index(n); d = math.hypot(p[1][j, 0] - gt[0], p[1][j, 1] - gt[1]) / diag
                        for t, k in zip(THR, ("05", "10", "20")): a[f"{gname}_{k}"] += int(d <= t)
        if len(row["instances"]) == 1: seq[row.get("series", row["group"])].append((row["instances"][0], ms[0]))
    rep = {}
    for key, a in acc.items():
        r = dict(instances=a["inst"], found=round(a["found"] / max(a["inst"], 1), 3))
        for g in groups:
            T = a[f"{g}_T"]; r[f"{g}_n_points"] = len(groups[g]); r[f"{g}_T"] = T
            for k in ("05", "10", "20"): r[f"{g}_pck{k}"] = round(a[f"{g}_{k}"] / T, 4) if T else None
        rep[key] = r
    # jitter over consecutive frames of a series / clip (C points the model predicts)
    jit = {}
    cidx = [names.index(n) for n in groups["C"]]
    for sid, lst in seq.items():
        steps, found = [], sum(p is not None for _, p in lst)
        for (g1, p1), (g2, p2) in zip(lst, lst[1:]):
            if p1 is None or p2 is None: continue
            b = p1[0]; diag = math.hypot(b[2] - b[0], b[3] - b[1])
            for n, j in zip(groups["C"], cidx):
                if p1[1][j, 2] < 0.3 or p2[1][j, 2] < 0.3: continue
                dp = p2[1][j, :2] - p1[1][j, :2]
                if g1 is not None:
                    a1, a2 = g1["kp"].get(n), g2["kp"].get(n)
                    if not a1 or not a2 or a1[2] <= 0 or a2[2] <= 0: continue
                    dp = dp - (np.array(a2[:2]) - np.array(a1[:2]))
                steps.append(float(np.hypot(*dp)) / diag)
        jit[sid] = dict(frames=len(lst), det_rate=round(found / max(len(lst), 1), 3),
                        mean_conf=round(float(np.mean([p[2] for _, p in lst if p is not None])), 3) if found else None,
                        jitter_diag=round(float(np.mean(steps)), 4) if steps else None)
    if jit: rep["_series"] = jit
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs/k3")); ap.add_argument("--out", default=str(ROOT / "runs/k3_eval"))
    ap.add_argument("--device", default=None); ap.add_argument("--only", nargs="*", default=None); ap.add_argument("--force", action="store_true")
    ap.add_argument("--sets", nargs="*", default=SETS)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    dev = a.device or ("0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    data = {}
    for s in a.sets:
        p = ROOT / "datasets/k3_eval" / f"{s}.jsonl"
        if p.exists(): data[s] = [json.loads(l) for l in open(p)]
        else: print(f"[eval] set {s} missing ({p}), skipped")
    os.makedirs(a.out, exist_ok=True)
    for name, X, seed, w, names in model_list(a.runs, a.only):
        op = Path(a.out) / f"{name}.json"
        if op.exists() and not a.force and op.stat().st_mtime > w.stat().st_mtime:
            print(f"[eval] {name}: done, skipped"); continue
        t0 = time.time(); model = YOLO(str(w))
        nk = int(model.model.model[-1].kpt_shape[0])
        assert nk == len(names), f"{name}: model has {nk} key points, config set has {len(names)}"
        res = dict(model=name, variant=X, seed=seed, weights=os.path.relpath(w, ROOT), kpt_names=names, device=dev, sets={})
        for s, rows in data.items():
            P = predict(model, [r["image"] for r in rows], dev)
            res["sets"][s] = score_set(rows, P, names)
        res["seconds"] = round(time.time() - t0, 1)
        op.write_text(json.dumps(res, indent=1))
        rc = res["sets"].get("real_cctv", {}).get("ALL", {})
        print(f"[eval] {name}: real_cctv found {rc.get('found')} C@0.1 {rc.get('C_pck10')} own@0.1 {rc.get('own_pck10')} ({res['seconds']} s)")


if __name__ == "__main__":
    main()
