"""Real 76 frames: found / PCK at lower detection thresholds (separates box confidence from keypoint quality)."""
import sys, glob, os, json
src = open("scripts/eval_v11m.py").read().split("\ndef sheet(")[0]
sys.argv = ["x", "/tmp/unused"]; exec(src)
ri = sorted(glob.glob("datasets/noctalo22/images/val/*.jpg"))
grp = [("wyze" if "wyze" in os.path.basename(i) else "night" if "night" in os.path.basename(i) else "day") for i in ri]
out = {}
for name, W in [("pose_v11m", "runs/pose_v11m/train/weights/best.pt"), ("pose_v11m2", "runs/pose_v11m2/train/weights/best.pt")]:
    m = YOLO(W)
    for c in (0.25, 0.1, 0.05):
        r = score(ri, predict(m, ri, conf=c), grp)
        for g in ("ALL", "day", "night"):
            x = r[g]; print(name, c, g, x.get("found"), x.get("pck05"), x.get("pck10"), x.get("pck20"), x.get("hoof_pck05_all", ""))
        out[f"{name}@{c}"] = r
json.dump(out, open("research/legs_fix/real_conf_sweep.json", "w"), indent=1, default=str)
