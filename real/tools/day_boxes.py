import cv2, numpy as np, glob, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import ROOT, ZONES
cam = sys.argv[1]
fs = sorted(glob.glob(f"{ROOT}/images/val/{cam}_*.jpg")); G = [cv2.imread(f) for f in fs]
bg = np.median(np.stack(G), 0).astype(np.uint8)
zm = np.zeros(G[0].shape[:2], np.uint8); cv2.fillPoly(zm, [np.array(ZONES[cam], np.int32)], 255)
out = {}
for f, g in zip(fs, G):
    n = os.path.basename(f)[:-4]
    d = cv2.absdiff(cv2.GaussianBlur(g,(0,0),2), cv2.GaussianBlur(bg,(0,0),2)).max(2); d = cv2.bitwise_and(d, zm)
    m = (d > 40).astype(np.uint8)*255; m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5,5),np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9,9),np.uint8))
    ys, xs = np.nonzero(m); out[n] = None if len(xs) < 600 else [int(np.percentile(xs,1)), int(np.percentile(ys,1)), int(np.percentile(xs,99)), int(np.percentile(ys,99)), int(len(xs))]
json.dump(out, open(f"{ROOT}/v2/{cam}_boxes.json","w"))
from PIL import Image, ImageDraw
fs2 = sorted(out); cols = 8; w, h = 240, 180 if cam=="day_stable1" else 134
sh = Image.new("RGB",(cols*w, ((len(fs2)+cols-1)//cols)*h))
for i, n in enumerate(fs2):
    im = Image.open(f"{ROOT}/images/val/{n}.jpg").convert("RGB"); d = ImageDraw.Draw(im)
    if out[n]: d.rectangle(out[n][:4], outline=(255,0,0), width=3)
    d.text((6,6), n[-3:], fill=(255,255,0)); sh.paste(im.resize((w,h)), ((i%cols)*w, (i//cols)*h))
sh.save(f"{ROOT}/v2/{cam}_boxes.jpg", quality=85)
print({n[-3:]: (v and v[:4]) for n, v in out.items()})
