"""python zone.py <zones.json> <cam> <image> <out> [scale=2]  -- zone polygon over a frame (outside greyed out, outline red)"""
import sys, json
from PIL import Image, ImageDraw
zf, cam, src, out = sys.argv[1:5]
sc = float(sys.argv[5]) if len(sys.argv) > 5 else 2
poly = json.load(open(zf))[cam]
im = Image.open(src).convert("RGB")
m = Image.new("L", im.size, 0); ImageDraw.Draw(m).polygon([tuple(p) for p in poly], fill=255)
grey = Image.new("RGB", im.size, (114,114,114))
dim = Image.blend(im, grey, 0.75)
res = Image.composite(im, dim, m).resize((int(im.width*sc), int(im.height*sc)), Image.LANCZOS)
d = ImageDraw.Draw(res)
P = [(x*sc, y*sc) for x, y in poly]
d.line(P + [P[0]], fill=(255,0,0), width=2)
for i, (x, y) in enumerate(P): d.ellipse([x-3,y-3,x+3,y+3], fill=(255,255,0))
res.save(out)
