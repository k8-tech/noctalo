"""Training of the first model on dataset v1: python train_v1.py [resume]. yolo26s-pose, imgsz 640, batch 16, MPS, time limit 5.25 h (budget 6 h with evaluation)."""
import os, sys
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from ultralytics import YOLO
last = "runs/pose_v1/train/weights/last.pt"
if len(sys.argv) > 1 and sys.argv[1] == "resume":
    YOLO(last).train(resume=True)
else:
    m = YOLO(os.path.expanduser("~/noctalo-runs/w/yolo26s-pose.pt"))
    m.train(data="datasets/noctalo22_v1/data.yaml", epochs=120, time=5.25, imgsz=640, batch=16, device="mps", workers=4, cache="ram", save_period=5, patience=0,
            project=os.path.abspath("runs/pose_v1"), name="train", exist_ok=True)
