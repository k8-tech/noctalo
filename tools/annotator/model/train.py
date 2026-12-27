"""Train the 26-point pre-annotation model.
  python tools/annotator/model/train.py --base    first model (long, synthetic + external real + whatever is approved)
  python tools/annotator/model/train.py           fine-tune the current model after a batch is approved (short)
  python tools/annotator/model/train.py --smoke   a few batches, checks that everything runs
The new weights replace runs/anno26/current.pt only if the score on the held-out real frames does not get worse."""
import argparse, json, math, os, shutil, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from common import *
sys.path.insert(0, str(ROOT / "scripts/k3"))
import torch
import masked_pose, train_k3
import dataset
from ultralytics import YOLO
from ultralytics.models.yolo.pose import PoseTrainer

def start_weights():
    """current.pt, else init.pt (a K3 29-point model copied from the GPU box), else the local synthetic-only pose_v11m2."""
    for p in (RUNS / "current.pt", RUNS / "init.pt", ROOT / "runs/pose_v11m2/train/weights/best.pt"):
        if p.exists(): return p
    raise SystemExit("no starting weights found")

def src_names(model):
    """Point names of an older checkpoint, renamed to the new ones where they correspond."""
    k = model.model[-1].kpt_shape[0]
    names = train_k3.SC["sets"][{22: "S22_current", 29: "S29"}.get(k, "S22_current")]["names"]
    assert len(names) == k, f"unsupported checkpoint with {k} points"
    return [OLD.get(n, n) for n in names]

class Trainer26(PoseTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if weights is not None and weights.model[-1].kpt_shape[0] != 26:
            train_k3.transfer_head(model, weights, src_names(weights), NAMES)
        return model

def score(weights):
    """Held-out approved real frames: share of the reviewer's points found within 10 % of the horse box diagonal."""
    frames = [(b, n, c) for b, n, c in approved() if held_out(n)]
    if not frames or not weights.exists(): return None
    m = YOLO(str(weights))
    if m.model.model[-1].kpt_shape[0] != 26: return None
    hit = tot = 0
    for b, n, c in frames:
        r = m.predict(zone_image(ANNO / b / "images" / f"{n}.jpg", n), conf=0.1, verbose=False, device="cpu")[0]
        pl = [p for p in c["points"] if p[2]]
        d = math.hypot(max(p[0] for p in pl) - min(p[0] for p in pl), max(p[1] for p in pl) - min(p[1] for p in pl))
        k = r.keypoints.xy[int(r.boxes.conf.argmax())].tolist() if len(r.boxes) else None
        for i, p in enumerate(c["points"]):
            if p[2] == 2:
                tot += 1; hit += bool(k and math.hypot(k[i][0] - p[0], k[i][1] - p[1]) < 0.1 * d)
    return dict(frames=len(frames), points=tot, pck10=round(hit / max(tot, 1), 3))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int); a = ap.parse_args()
    info = dataset.build()
    if not (a.base or a.smoke):
        if not (RUNS / "current.pt").exists(): raise SystemExit("no 26-point model yet: run with --base first")
        if not info["approved_real"]: raise SystemExit("no approved real frames to learn from")
    masked_pose.install()
    init = start_weights(); RUNS.mkdir(parents=True, exist_ok=True)
    name = "smoke" if a.smoke else time.strftime(("base_" if a.base else "tune_") + "%Y%m%d_%H%M")
    kw = dict(model=str(init), data=str(DATA / "data.yaml"), imgsz=640, batch=16, device="mps" if torch.backends.mps.is_available() else "cpu",
              project=str(RUNS), name=name, exist_ok=True, patience=0, workers=4, plots=False)
    if a.smoke: kw.update(epochs=1, fraction=0.04, workers=0, amp=False, val=False)
    elif a.base: kw.update(epochs=a.epochs or 40, close_mosaic=8, cache="ram")
    else: kw.update(epochs=a.epochs or 12, close_mosaic=4, lr0=0.0002, optimizer="AdamW", warmup_epochs=1, freeze=10)
    tr = Trainer26(overrides=kw); tr.train()
    if a.smoke: print("smoke ok"); return
    new = tr.best if tr.best.exists() else tr.last
    before, after = score(RUNS / "current.pt"), score(new)
    keep = before is None or after is None or after["pck10"] >= before["pck10"]
    if keep: shutil.copy(new, RUNS / "current.pt")
    rec = dict(run=name, start=str(init.relative_to(ROOT)), data=info, held_out_before=before, held_out_after=after, promoted=keep)
    with open(RUNS / "history.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))

if __name__ == "__main__":
    main()
