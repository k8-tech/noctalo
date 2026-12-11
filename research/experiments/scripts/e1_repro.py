"""E1 exact reproduction: eval_v1.predict style (list of paths, batches of 16, conf 0.25, imgsz 640, cpu)."""
import sys, json; sys.path.insert(0, "/home/user/exp"); from lib import *
from ultralytics import YOLO
M = YOLO(POSE_W); items = real_items(); imgs = [i["img"] for i in items]; P = []
for i in range(0, len(imgs), 16):
    for r in M.predict(imgs[i:i+16], imgsz=640, conf=0.25, device="cpu", verbose=False): P.append(best_det(r))
rep = score(items, P); print(json.dumps(short(rep))); json.dump(rep, open("/home/user/exp/out/e1_repro.json", "w"), indent=1)
