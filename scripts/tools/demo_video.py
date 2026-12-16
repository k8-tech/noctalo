"""Demo MP4s of one rendered motion series with pose model predictions.
python scripts/tools/demo_video.py <render_dir> <seq_id> <out_dir> <name> name=weights [name=weights ...] [--fps 5] [--main pose_v11m2] [--three 1]
<render_dir>/images/train/<seq>_fNNN.jpg (camera output, mild CCTV) + labels/train/<seq>_fNNN.txt (YOLO-pose GT).
Writes (H.264 via OpenCV/AVFoundation 'avc1', even frame size):
  <name>_render.mp4   frames as rendered
  <name>_pred.mp4     predictions of --main model: skeleton coloured by limb, box + confidence
  <name>_compare.mp4  GT | --main prediction, frame number and per-frame PCK@0.1 (of GT box diagonal)
  <name>_3way.mp4     (with --three 1) GT | each model in the order given
  <name>_pck.json     per-frame PCK@0.05 / @0.1 / @0.2 and found flag per model, plus clip means"""
import os, sys, glob, json, math
import numpy as np, cv2
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from ultralytics import YOLO
a = sys.argv[1:]; opt = {}
for k in ("--fps", "--main", "--three"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
RD, SEQ, OUT, NAME = a[:4]; MODELS = [x.split("=", 1) for x in a[4:]]
FPS = float(opt.get("--fps", 5)); MAIN = opt.get("--main", MODELS[-1][0]); THREE = opt.get("--three") == "1"
os.makedirs(OUT, exist_ok=True)
# NOCTALO-22 order (configs/noctalo22-pose.yaml)
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof",
       "r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
# limb -> (BGR colour, edges)
LIMBS = dict(head=((255, 200, 0), [(2,0),(2,1),(0,1),(0,17),(1,18),(17,3),(18,3),(2,3)]), spine=((255, 255, 255), [(3,19),(19,20),(20,4),(4,21)]),
             LF=((0, 0, 255), [(19,5),(5,6),(6,7)]), RF=((0, 165, 255), [(19,8),(8,9),(9,10)]),
             LH=((255, 0, 255), [(20,11),(11,12),(12,13)]), RH=((0, 255, 0), [(20,14),(14,15),(15,16)]))
imgs = sorted(glob.glob(f"{RD}/images/*/{SEQ}_f*.jpg")); assert imgs, f"no frames for {SEQ} in {RD}"

def gt_of(img, shape):
    lab = img.replace("/images/", "/labels/")[:-4] + ".txt"
    if not os.path.exists(lab): return None
    t = open(lab).read().split()
    if len(t) < 71: return None
    h, w = shape[:2]; v = np.array(t[1:71], float); b = v[:4] * [w, h, w, h]; kp = v[4:].reshape(22, 3).copy(); kp[:, 0] *= w; kp[:, 1] *= h
    return dict(box=np.array([b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2]), kp=kp, diag=math.hypot(b[2], b[3]))

def iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1])); i = ix * iy
    return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i + 1e-9)

def pck(p, gt):
    """Same rule as scripts/eval_v11m.py: GT points with v > 0; a missed horse (no box with IoU >= 0.3) counts every point as a miss."""
    if gt is None: return None
    vis = gt["kp"][:, 2] > 0; n = int(vis.sum())
    if n == 0: return None
    found = p is not None and iou(p[0], gt["box"]) >= 0.3
    if not found: return dict(found=False, n=n, pck05=0.0, pck10=0.0, pck20=0.0)
    d = np.hypot(*(p[1][vis, :2] - gt["kp"][vis, :2]).T) / gt["diag"]
    return dict(found=True, n=n, pck05=float((d <= 0.05).mean()), pck10=float((d <= 0.1).mean()), pck20=float((d <= 0.2).mean()))

def draw_pose(im, kp, thr=0.3, box=None, conf=None, label=None):
    s = max(1, round(im.shape[1] / 640))
    if box is not None:
        x0, y0, x1, y1 = box.astype(int); cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 255), s)
        if conf is not None: cv2.putText(im, f"horse {conf:.2f}", (x0 + 2, max(y0 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (0, 255, 255), s)
    for col, ed in LIMBS.values():
        for u, v in ed:
            if kp[u, 2] > thr and kp[v, 2] > thr: cv2.line(im, tuple(kp[u, :2].astype(int)), tuple(kp[v, :2].astype(int)), col, 2 * s, cv2.LINE_AA)
    for j in range(22):
        if kp[j, 2] > thr: cv2.circle(im, tuple(kp[j, :2].astype(int)), 3 * s, (20, 20, 20), -1); cv2.circle(im, tuple(kp[j, :2].astype(int)), 2 * s, (255, 255, 255), -1)
    if label: tag(im, label, (6, 20))
    return im

def tag(im, t, org, col=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)       # dark plate (a thick outline shifts the glyph advance)
    x, y = org; sub = im[max(y - th - 4, 0):y + 5, max(x - 3, 0):x + tw + 3]; sub[:] = (sub * 0.35).astype(np.uint8)
    cv2.putText(im, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

def writer(path, w, h):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), FPS, (w - w % 2, h - h % 2)); assert vw.isOpened(), path; return vw

frames = [cv2.imread(i) for i in imgs]; GT = [gt_of(i, f.shape) for i, f in zip(imgs, frames)]
P = {}
for name, W in MODELS:
    m = YOLO(W); P[name] = []
    for r in m.predict(imgs, imgsz=640, conf=0.25, device="mps", verbose=False, stream=True):
        if r.boxes is None or len(r.boxes) == 0: P[name].append(None); continue
        j = int(r.boxes.conf.argmax()); P[name].append((r.boxes.xyxy[j].cpu().numpy(), r.keypoints.data[j].cpu().numpy(), float(r.boxes.conf[j])))
S = {name: [pck(p, g) for p, g in zip(P[name], GT)] for name in P}
def mean(name, k):
    v = [s for s in S[name] if s]; T = sum(s["n"] for s in v); return round(sum(s[k] * s["n"] for s in v) / max(T, 1), 3)
summ = {name: dict(frames=len(imgs), found=sum(1 for s in S[name] if s and s["found"]), pck05=mean(name, "pck05"), pck10=mean(name, "pck10"), pck20=mean(name, "pck20")) for name in P}
json.dump(dict(seq=SEQ, render_dir=RD, fps=FPS, models=dict(MODELS), summary=summ, per_frame={n: S[n] for n in S}), open(f"{OUT}/{NAME}_pck.json", "w"), indent=1)
print(json.dumps(summ, indent=1))

h, w = frames[0].shape[:2]
vr = writer(f"{OUT}/{NAME}_render.mp4", w, h); vp = writer(f"{OUT}/{NAME}_pred.mp4", w, h); vc = writer(f"{OUT}/{NAME}_compare.mp4", 2 * w, h)
v3 = writer(f"{OUT}/{NAME}_3way.mp4", w * (1 + len(MODELS)), h) if THREE else None
crop = lambda im: im[:h - h % 2, :im.shape[1] - im.shape[1] % 2]
for f, (im, g) in enumerate(zip(frames, GT)):
    vr.write(crop(im))
    p = P[MAIN][f]
    pim = draw_pose(im.copy(), p[1], box=p[0], conf=p[2]) if p else im.copy()
    if not p: tag(pim, "no horse found", (6, 40), (0, 0, 255))
    vp.write(crop(pim))
    gim = im.copy()
    if g is not None: draw_pose(gim, g["kp"], thr=0.5, box=g["box"])
    tag(gim, f"ground truth   f{f:03d}", (6, 20))
    def side(name):
        q = P[name][f]; x = draw_pose(im.copy(), q[1], box=q[0], conf=q[2]) if q else im.copy(); s = S[name][f]
        tag(x, f"{name}   f{f:03d}", (6, 20))
        tag(x, f"PCK@0.1 {s['pck10']:.2f}" + ("" if s["found"] else "  (missed)") if s else "PCK n/a", (6, 42), (0, 255, 0) if s and s["pck10"] >= 0.7 else (0, 200, 255))
        return x
    vc.write(crop(np.hstack([gim, side(MAIN)])))
    if v3: v3.write(crop(np.hstack([gim] + [side(n) for n, _ in MODELS])))
for v in (vr, vp, vc, v3):
    if v: v.release()
print("wrote", sorted(x for x in os.listdir(OUT) if x.startswith(NAME)))
