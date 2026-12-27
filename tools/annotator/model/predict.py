"""New batch of real frames drafted by the model: python tools/annotator/model/predict.py [count]
Takes frames that are in no batch yet, evenly from the three videos, writes real/anno26/batch_XX/{images,draft}."""
import json, os, shutil, sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from common import *
from ultralytics import YOLO

weights = RUNS / "current.pt"
if not weights.exists(): raise SystemExit("no 26-point model yet: run train.py --base first")
count = int(sys.argv[1]) if len(sys.argv) > 1 else 20
used = {f.stem for f in ANNO.glob("batch_*/draft/*.json")}
groups = {}
for f in sorted((ROOT / "real/images/val").glob("*.*")):
    if f.stem not in used: groups.setdefault(f.stem.rsplit("_", 1)[0], []).append(f)
picks = []
for g in groups.values():
    k = min(len(g), -(-count // len(groups)))
    picks += [g[int(i * len(g) / k)] for i in range(k)]   # spread over the video, neighbours are near-duplicates
picks = picks[:count]
if not picks: raise SystemExit("every real frame is already in a batch")
n = 1 + max([int(d.name.split("_")[1]) for d in ANNO.glob("batch_*")], default=0)
batch = ANNO / f"batch_{n:02d}"
for d in ("images", "draft", "checked"): (batch / d).mkdir(parents=True)
model = YOLO(str(weights)); found = 0
for f in picks:
    dst = batch / "images" / f"{f.stem}.jpg"; Image.open(f).convert("RGB").save(dst, quality=95)
    r = model.predict(zone_image(dst, f.stem), conf=0.1, verbose=False, device="cpu")[0]
    pts = [[0, 0, 0] for _ in NAMES]
    if len(r.boxes):
        i = int(r.boxes.conf.argmax()); found += 1
        for j, ((x, y), c) in enumerate(zip(r.keypoints.xy[i].tolist(), r.keypoints.conf[i].tolist())):
            if c >= 0.2: pts[j] = [round(x, 1), round(y, 1), 2 if c >= 0.5 else 1]
    W, H = Image.open(dst).size
    (batch / "draft" / f"{f.stem}.json").write_text(json.dumps(dict(image=f.stem, width=W, height=H, points=pts)))
print(f"{batch.name}: {len(picks)} frames, horse found on {found}")
