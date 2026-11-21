"""Rough horse box per night frame by background subtraction (median of all night frames), then crop +30%, x4, CLAHE and gamma variants."""
import cv2, numpy as np, glob, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import ROOT, ZONES
fs = sorted(glob.glob(ROOT + "/images/val/night_stable1_*.jpg"))
G = [cv2.imread(f, 0) for f in fs]
bg = np.median(np.stack(G), 0).astype(np.uint8)
poly = np.array(ZONES["night_stable1"], np.int32)
zm = np.zeros(G[0].shape, np.uint8); cv2.fillPoly(zm, [poly], 255)
boxes = {}
for f, g in zip(fs, G):
    n = os.path.basename(f)[:-4]
    d = cv2.absdiff(cv2.GaussianBlur(g, (0,0), 3), cv2.GaussianBlur(bg, (0,0), 3))
    d = cv2.bitwise_and(d, zm); m = (d > 22).astype(np.uint8)*255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7,7), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15,15), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 800: boxes[n] = None; continue
    boxes[n] = [int(np.percentile(xs,1)), int(np.percentile(ys,1)), int(np.percentile(xs,99)), int(np.percentile(ys,99))]
    if int(n[-3:]) >= 29: boxes[n][1] = min(boxes[n][1], 55); boxes[n][0] -= 25   # standing frames: head reaches the back wall
json.dump(boxes, open(ROOT + "/v2/night_rough_boxes.json", "w"))
clahe = cv2.createCLAHE(3.0, (4,4))
for f, g in zip(fs, G):
    n = os.path.basename(f)[:-4]; b = boxes[n]
    if b is None: continue
    x0,y0,x1,y1 = b; w,h = x1-x0, y1-y0; s = max(w,h); cx,cy = (x0+x1)/2,(y0+y1)/2; s = s*1.3
    X0,Y0,X1,Y1 = int(max(0,cx-s/2)),int(max(0,cy-s/2)),int(min(g.shape[1],cx+s/2)),int(min(g.shape[0],cy+s/2))
    json.dump([X0,Y0,X1,Y1], open(f"{ROOT}/v2/night_crops/{n}.crop.json","w"))
    c = g[Y0:Y1, X0:X1]; c = cv2.resize(c, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(f"{ROOT}/v2/night_crops/{n}_clahe.png", clahe.apply(c))
    gam = (255*(c/255.0)**0.6).astype(np.uint8)
    cv2.imwrite(f"{ROOT}/v2/night_crops/{n}_gamma.png", gam)
    cv2.imwrite(f"{ROOT}/v2/night_crops/{n}_raw.png", c)
print(sum(b is not None for b in boxes.values()), "of", len(boxes))
print({k: v for k, v in boxes.items() if v is None})
