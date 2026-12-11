"""E6 PILOT: fine-tune pose_v1 best.pt on CPU with a few real frames of ONE video + synthetic pool at several ratios.
usage: python e6_finetune.py <train_group: night|day> <n_real> <ratio_syn_per_real (0,1,4) or -1 for syn-only control> [target_steps]
Real train = first n_real labelled frames (sorted by frame number) of that video; same-video test = the remaining labelled frames of
that video (TEMPORAL LEAKAGE: same horse/camera/light, neighbouring moments); cross-group test = the other groups (never trained on).
Synthetic pool = 100 synthetic val frames + test_sequences seq_01..seq_03 (60); seq_04, seq_05 held out for synthetic retention.
Fixed budget of ~target_steps optimizer steps (batch 8) so ratios are compared at equal compute."""
import sys, json, math, random, shutil, glob, numpy as np, cv2
sys.path.insert(0, "/home/user/exp"); from lib import *
from ultralytics import YOLO
grp, n_real, ratio = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 120
name = f"{grp}{n_real}_syn{'only' if ratio < 0 else ratio}"; D = f"/home/user/exp/ft/{name}"; shutil.rmtree(D, ignore_errors=True)
real = [it for it in real_items() if it["gt"] is not None]
g_items = sorted([it for it in real if it["group"] == grp], key=lambda it: it["name"])
tr_real = g_items[:n_real]; te_same = g_items[n_real:]; te_cross = [it for it in real if it["group"] != grp]
pool = syn_items() + [it for it in syn_items(seq=True) if any(s in it["img"] for s in ("seq_01", "seq_02", "seq_03"))]
syn_hold = [it for it in syn_items(seq=True) if any(s in it["img"] for s in ("seq_04", "seq_05"))]
random.seed(0); n_syn = (len(tr_real) if ratio < 0 else len(tr_real) * ratio) if ratio != 0 else 0
if ratio < 0: n_syn = 4 * n_real
if ratio == 99: n_syn = 0
syn_tr = random.sample(pool, n_syn); train = ([] if ratio < 0 else tr_real) + syn_tr
for sub in ("images/train", "labels/train"): os.makedirs(f"{D}/{sub}", exist_ok=True)
for it in train:
    b = it["name"][:-4]; lab = it["img"].replace("/images/", "/labels/")[:-4] + ".txt"
    os.symlink(it["img"], f"{D}/images/train/{b}.jpg"); shutil.copy(lab, f"{D}/labels/train/{b}.txt")
open(f"{D}/data.yaml", "w").write(f"path: {D}\ntrain: images/train\nval: images/train\nnames:\n  0: horse\nkpt_shape: [22, 3]\nflip_idx: {FLIP}\n")
epochs = max(1, round(steps / math.ceil(len(train) / 8)))
if ratio == 99:
    F = YOLO(POSE_W); name = f"{grp}{n_real}_no_finetune"; epochs = 0; syn_tr = []; train = []
else:
  M = YOLO(POSE_W)
  M.train(data=f"{D}/data.yaml", epochs=epochs, imgsz=480, batch=8, device="cpu", workers=2, optimizer="AdamW", lr0=0.0005, lrf=0.2, warmup_epochs=min(1, epochs * 0.1),
        val=False, plots=False, project=f"{D}/run", name="t", exist_ok=True, verbose=False, seed=0, deterministic=True, amp=False, close_mosaic=0)
  F = YOLO(f"{D}/run/t/weights/last.pt")
def ev(items, imgsz):
    P = [best_det(F.predict(it["img"], imgsz=imgsz, conf=0.01, device="cpu", verbose=False)[0]) for it in items]
    return {f"conf{c}": score(items, [p if p is not None and p[2] >= c else None for p in P]) for c in (0.25, 0.05)}
R = dict(name=name, n_train_real=0 if ratio in (-1, 99) else len(tr_real), n_train_syn=len(syn_tr), epochs=epochs, approx_steps=epochs * math.ceil(max(len(train),1) / 8),
         train_real_frames=[it["name"] for it in tr_real] if ratio >= 0 else [], test_same_video_frames=[it["name"] for it in te_same])
for sz in (480, 640):
    R[f"imgsz{sz}"] = dict(same_video=ev(te_same, sz), cross_group=ev(te_cross, sz), syn_holdout_seq04_05=ev(syn_hold, sz))
json.dump(R, open(f"/home/user/exp/out/e6_{name}.json", "w"), indent=1)
print(name, "epochs", epochs, {sz: {k: short(R[f'imgsz{sz}'][k]['conf0.25']) for k in ('same_video', 'cross_group', 'syn_holdout_seq04_05')} for sz in (480, 640)}, flush=True)
