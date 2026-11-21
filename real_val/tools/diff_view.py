"""python diff_view.py <frame> <out> : mine (circles, labelled) vs blind second look (crosses) on CLAHE crop"""
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from lib import ROOT, NAMES
from PIL import Image, ImageDraw
n, out = sys.argv[1], sys.argv[2]
a = json.load(open(f"{ROOT}/annot_v2/{n}.json"))["kpts"]; b = json.load(open(f"{ROOT}/v2/second_look/{n}.json"))["kpts"]
crop = (190,40,530,440) if int(n[-3:]) >= 29 else (190,150,530,450)
sc = 3; im = Image.open(f"{ROOT}/v2/clahe_full/{n}.png").convert("RGB").crop(crop); im = im.resize((im.width*sc, im.height*sc), Image.LANCZOS)
d = ImageDraw.Draw(im); S = lambda p: ((p[0]-crop[0])*sc, (p[1]-crop[1])*sc)
for k in NAMES:
    i = NAMES.index(k)
    if k in a and a[k][2] > 0:
        x, y = S(a[k]); d.ellipse([x-5,y-5,x+5,y+5], outline=(0,255,0), width=2); d.text((x+6,y-12), str(i), fill=(0,255,0))
    if k in b and b[k][2] > 0:
        x, y = S(b[k]); d.line([x-6,y-6,x+6,y+6], fill=(255,60,60), width=2); d.line([x-6,y+6,x+6,y-6], fill=(255,60,60), width=2); d.text((x+6,y+2), str(i), fill=(255,60,60))
d.text((5,5), n + "  green=mine, red=blind", fill=(255,255,0)); im.save(out)
