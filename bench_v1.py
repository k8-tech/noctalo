"""Speed measurement before training: python bench_v1.py <imgsz> <batch>  (a few iterations on MPS, prints s/iter and estimated epochs in 5.25 h)."""
import os, sys, time
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from ultralytics import YOLO
imgsz, batch = int(sys.argv[1]), int(sys.argv[2]); frac = 0.2
m = YOLO(os.path.expanduser("~/noctalo-runs/w/yolo26s-pose.pt")); t = time.time()
m.train(data="datasets/noctalo22_v1/data.yaml", epochs=1, fraction=frac, imgsz=imgsz, batch=batch, device="mps", workers=4, cache="ram", val=False, plots=False,
        project="runs/bench", name=f"s{imgsz}b{batch}", exist_ok=True, verbose=False)
dt = time.time() - t; its = int(900 * frac / batch) + 1
print(f"BENCH imgsz={imgsz} batch={batch}: {dt:.0f} s total for {its} iters (incl. startup) -> upper bound {dt / its:.2f} s/iter, epoch of 900 frames <= {dt / its * (900 / batch):.0f} s")
