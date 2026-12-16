"""Side-by-side predictions of pose_v11m vs pose_v11m2 on real CCTV frames (green = GT, red = prediction, yellow = hooves)."""
import sys, glob, os
src = open("scripts/eval_v11m.py").read().split("\n# ---------------------------------------------------------------- sets")[0]
sys.argv = ["x", "/tmp/unused"]; exec(src)
OUT = "runs/pose_v11m2/demo"
ri = sorted(glob.glob("datasets/noctalo22/images/val/*.jpg"))
pick = {g: [i for i in ri if os.path.basename(i).startswith(g)] for g in ("night_stable1", "day_stable1", "day_wyze")}
sel = {g: v[::max(1, len(v) // 8)][:8] for g, v in pick.items()}
M = [("pose_v11m", "runs/pose_v11m/train/weights/best.pt"), ("pose_v11m2", "runs/pose_v11m2/train/weights/best.pt")]
for name, W in M:
    m = YOLO(W)
    for g, imgs in sel.items():
        sheet(imgs, predict(m, imgs, conf=0.1), f"{OUT}/{g}_{name}.jpg", cols=4, w=480)
for g in sel:
    a = cv2.imread(f"{OUT}/{g}_pose_v11m.jpg"); b = cv2.imread(f"{OUT}/{g}_pose_v11m2.jpg")
    bar = lambda t: cv2.putText(np.zeros((40, a.shape[1], 3), np.uint8), t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(f"{OUT}/compare_{g}.jpg", np.vstack([bar(f"{g}: pose_v11m (old)"), a, bar(f"{g}: pose_v11m2 (rigid legs)"), b]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(os.listdir(OUT))
