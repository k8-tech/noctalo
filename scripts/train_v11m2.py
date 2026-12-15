"""Train pose_v11m2 on the v0.11m2 (rigid-leg) motion dataset: python scripts/train_v11m2.py [epochs=54] [resume]
Same recipe as pose_v10s (scripts/train_v10s.py): yolo26s-pose warm-started from runs/pose_v1/train/weights/best.pt, imgsz 640, batch 16, MPS,
RAM cache, default Ultralytics augmentations (mosaic, hsv, translate 0.1, scale 0.5, fliplr 0.5 with the data.yaml flip_idx), close_mosaic 10.
Difference: an EPOCH budget instead of a wall-clock budget (pose_v10s planned 54 epochs in its time budget, ran 35 because the laptop slept
and never reached its mosaic-off phase). 54 epochs here, the last 10 without mosaic. Output: runs/pose_v11m2/train."""
import os, sys
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from ultralytics import YOLO
ep = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 54
last = "runs/pose_v11m2/train/weights/last.pt"
if "resume" in sys.argv[1:]: YOLO(last).train(resume=True)
else:
    YOLO("runs/pose_v1/train/weights/best.pt").train(data="datasets/noctalo22_v11m2/data.yaml", epochs=ep, imgsz=640, batch=16, device="mps", workers=4,
        cache="ram", save_period=5, patience=0, close_mosaic=10, project=os.path.abspath("runs/pose_v11m2"), name="train", exist_ok=True)
