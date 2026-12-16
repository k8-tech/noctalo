"""Visual demo for Lex: pose_v11m vs pose_v11m2 on the labelled real frames (+ an unlabelled Wyze clip).
Run from repo root: .venv/bin/python research/v11m2_demo/make_demo.py"""
import sys, glob, os
src = open("scripts/eval_v11m.py").read().split("\n# ---------------------------------------------------------------- sets")[0]
sys.argv = ["x", "/tmp/unused"]; exec(src)
OUT = "research/v11m2_demo"; CONF = 0.05; TW = 533
NAMES = ["l_eye","r_eye","nose","poll","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
def col(a, b):  # colour per limb
    n = NAMES[a] + NAMES[b]
    if "l_front" in n or "l_carpus" in n or "l_shoulder" in n: return (255, 120, 0)
    if "r_front" in n or "r_carpus" in n or "r_shoulder" in n: return (0, 200, 255)
    if "l_" in n and ("hind" in n or "hock" in n or "stifle" in n): return (255, 0, 200)
    if "r_" in n and ("hind" in n or "hock" in n or "stifle" in n): return (0, 140, 255)
    return (80, 255, 80)
def draw(img, kp, box=None, conf=None, title="", miss=False):
    im = cv2.imread(img)
    if kp is not None:
        for u, v in SK:
            if kp[u, 2] > 0.3 and kp[v, 2] > 0.3: cv2.line(im, tuple(kp[u, :2].astype(int)), tuple(kp[v, :2].astype(int)), col(u, v), 3)
        for j in range(len(kp)):
            if kp[j, 2] > 0.3: cv2.circle(im, tuple(kp[j, :2].astype(int)), 5 if j in HI else 3, (0, 255, 255) if j in HI else (255, 255, 255), -1)
    if box is not None:
        x0, y0, x1, y1 = box.astype(int); cv2.rectangle(im, (x0, y0), (x1, y1), (200, 200, 200), 2)
        if conf is not None: cv2.putText(im, f"{conf:.2f}", (x0, max(y0 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    h, w = im.shape[:2]; im = cv2.resize(im, (TW, int(h * TW / w)))
    if miss: cv2.putText(im, "MISS", (TW // 2 - 60, im.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
    cv2.rectangle(im, (0, 0), (TW, 26), (0, 0, 0), -1); cv2.putText(im, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return im
def grid(rows, path, header):
    R = [np.hstack(r) for r in rows]; S = np.vstack(R)
    bar = np.zeros((44, S.shape[1], 3), np.uint8); cv2.putText(bar, header, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    S = np.vstack([bar, S]); q = 85
    while True:
        cv2.imwrite(path, S, [cv2.IMWRITE_JPEG_QUALITY, q])
        if os.path.getsize(path) < 2e6 or q < 40: break
        q -= 10
M = {"v11m": YOLO("runs/pose_v11m/train/weights/best.pt"), "v11m2": YOLO("runs/pose_v11m2/train/weights/best.pt")}
ri = sorted(glob.glob("datasets/noctalo22/images/val/*.jpg")); GT = {i: gt_of(i, l) for i, l in zip(ri, labs_of(ri))}
ri = [i for i in ri if GT[i] is not None]
P = {k: dict(zip(ri, predict(m, ri, conf=CONF))) for k, m in M.items()}
def frame_pck(i, p, t=0.1):
    g = GT[i]; bx = g["box"]; d = np.hypot(bx[2] - bx[0], bx[3] - bx[1]); vis = g["kp"][:, 2] > 0
    if p is None or iou(p[0], bx) < 0.3: return 0.0
    return float((np.hypot(*(p[1][vis, :2] - g["kp"][vis, :2]).T) < t * d).mean())
def row(i):
    r = []
    for k in ("v11m", "v11m2"):
        p = P[k][i]; ok = p is not None and iou(p[0], GT[i]["box"]) >= 0.3
        r.append(draw(i, p[1] if p else None, p[0] if p else None, p[2] if p else None, f"{os.path.basename(i)}  pose_{k}  PCK@0.1={frame_pck(i, p):.2f}", miss=not ok))
    g = GT[i]; r.append(draw(i, np.c_[g["kp"][:, :2], (g["kp"][:, 2] > 0).astype(float)], g["box"], None, "ground truth"))
    return r
for g, pre in (("day", "day_stable1"), ("night", "night_stable1"), ("wyze", "day_wyze")):
    imgs = [i for i in ri if os.path.basename(i).startswith(pre)]; imgs = imgs[::max(1, len(imgs) // 12)][:12]
    grid([row(i) for i in imgs], f"{OUT}/{g}.jpg", f"{g}: pose_v11m | pose_v11m2 | ground truth   (conf >= {CONF}; colours: L fore blue, R fore orange, L hind magenta, R hind amber)")
worst = sorted(ri, key=lambda i: frame_pck(i, P["v11m2"][i]))[:8]
grid([row(i) for i in worst], f"{OUT}/worst.jpg", "8 real frames where pose_v11m2 is worst (PCK@0.1 per frame)")
clip = sorted(glob.glob("real/images/val/day_wyze_*.jpg"))[:24]
cp = predict(M["v11m2"], clip, conf=CONF)
tiles = [draw(i, p[1] if p else None, p[0] if p else None, p[2] if p else None, os.path.basename(i), miss=p is None) for i, p in zip(clip, cp)]
grid([tiles[k:k + 3] for k in range(0, len(tiles), 3)], f"{OUT}/clip.jpg", "pose_v11m2 on 24 consecutive unlabelled Wyze frames (rugged horse, corner camera)")
# metrics
L = ["# pose_v11m vs pose_v11m2 on the labelled real frames (conf >= 0.05)", "", "| slice | model | found | PCK@0.05 | PCK@0.1 | PCK@0.2 | hoof PCK@0.05 | hoof PCK@0.1 |", "|---|---|---|---|---|---|---|---|"]
grp = [("wyze" if "wyze" in os.path.basename(i) else "night" if "night" in os.path.basename(i) else "day") for i in ri]
for k in M:
    r = score(ri, [P[k][i] for i in ri], grp)
    for s in ("ALL", "day", "night", "wyze"):
        x = r[s]; L.append(f"| {s} | pose_{k} | {x['found']} | {x['pck05']} | {x['pck10']} | {x['pck20']} | {x['hoof_pck05_mean']} | {x['hoof_pck10_mean']} |")
L += ["", "Files: day.jpg, night.jpg, wyze.jpg (v11m | v11m2 | GT), worst.jpg (8 worst v11m2 frames), clip.jpg (v11m2 on 24 unlabelled Wyze frames).",
      "found = top box IoU >= 0.3 with the GT box; misses count as 0 in PCK. Script: research/v11m2_demo/make_demo.py"]
open(f"{OUT}/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
