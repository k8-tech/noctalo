"""Train a pose model on the v0.10 series dataset: python scripts/train_v10s.py <hours> [init=pose_v1|coco] [resume]
init pose_v1 (default): warm start from runs/pose_v1/train/weights/best.pt (already trained on NOCTALO-22 v1 synthetic frames);
init coco: the Ultralytics yolo26s-pose checkpoint (pretrained on COCO people), as for pose_v1.
yolo26s-pose, imgsz 640, batch 16, MPS, cache in RAM, time limit <hours> (Ultralytics rescales the schedule to fit), checkpoints every 5 epochs.
Output: runs/pose_v10s/train (weights/best.pt, last.pt, results.csv/png)."""
import os, sys
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from ultralytics import YOLO
hours = float(sys.argv[1]); init = sys.argv[2] if len(sys.argv) > 2 else "pose_v1"
last = "runs/pose_v10s/train/weights/last.pt"
if "resume" in sys.argv[1:]:
    YOLO(last).train(resume=True)
else:
    w = "runs/pose_v1/train/weights/best.pt" if init == "pose_v1" else os.path.expanduser("~/noctalo-runs/w/yolo26s-pose.pt")
    YOLO(w).train(data="datasets/noctalo22_v10s/data.yaml", epochs=200, time=hours, imgsz=640, batch=16, device="mps", workers=4, cache="ram",
                  save_period=5, patience=0, close_mosaic=10, project=os.path.abspath("runs/pose_v10s"), name="train", exist_ok=True)
