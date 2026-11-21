import json, os
from PIL import Image, ImageDraw
NAMES = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof",
         "l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
LINKS = [(2,0),(2,1),(0,1),(0,17),(1,18),(17,3),(18,3),(2,3),(3,19),(19,20),(20,4),(4,21),(19,5),(5,6),(6,7),(19,8),(8,9),(9,10),(20,11),(11,12),(12,13),(20,14),(14,15),(15,16)]
RIGHT = {1,8,9,10,14,15,16,18}; LEFT = {0,5,6,7,11,12,13,17}
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ZONES = json.load(open(os.path.join(ROOT, "zones.json")))
def cam(name): return name.rsplit("_", 1)[0]
def inzone(poly, x, y):
    c = False; n = len(poly)
    for i in range(n):
        (x1,y1),(x2,y2) = poly[i], poly[(i+1)%n]
        if (y1>y) != (y2>y) and x < (x2-x1)*(y-y1)/(y2-y1)+x1: c = not c
    return c
def load(name):
    p = os.path.join(ROOT, os.environ.get("NOCTALO_ANNOT", "annot"), name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None
def fixed(name, a):
    """points as given: {name:[x,y,v]}; v=2 outside zone -> 1"""
    poly = ZONES[cam(name)]; out = []
    for n in NAMES:
        x, y, v = a["kpts"].get(n, [0,0,0])
        if v == 0: x = y = 0
        elif v == 2 and not inzone(poly, x, y): v = 1
        out.append([x, y, v])
    return out
def overlay(name, scale=3, out=None, crop=None, bg=None):
    a = load(name); im = Image.open(bg or os.path.join(ROOT, "images/val", name + ".jpg")).convert("RGB")
    W, H = im.size; x0, y0, x1, y1 = crop or (0, 0, W, H)
    im = im.crop((x0,y0,x1,y1)).resize((int((x1-x0)*scale), int((y1-y0)*scale)), Image.LANCZOS)
    d = ImageDraw.Draw(im); S = lambda p: ((p[0]-x0)*scale, (p[1]-y0)*scale)
    poly = ZONES[cam(name)]; P = [S(p) for p in poly]; d.line(P+[P[0]], fill=(255,0,255), width=1)
    if a and a.get("kpts"):
        k = fixed(name, a)
        for i, j in LINKS:
            if k[i][2] and k[j][2]:
                d.line([S(k[i]), S(k[j])], fill=(0,255,0) if (i in RIGHT or j in RIGHT) and not (i in LEFT or j in LEFT) else (255,160,0) if (i in LEFT or j in LEFT) and not (i in RIGHT or j in RIGHT) else (255,255,255), width=2)
        for i, (x, y, v) in enumerate(k):
            if not v: continue
            X, Y = S((x, y)); col = (0,255,0) if i in RIGHT else (255,160,0) if i in LEFT else (255,255,255)
            r = 5 if v == 2 else 4
            if v == 2: d.ellipse([X-r,Y-r,X+r,Y+r], fill=col, outline=(0,0,0))
            else: d.ellipse([X-r,Y-r,X+r,Y+r], outline=col, width=2)
            d.text((X+6, Y-5), str(i), fill=(255,60,60))
        if a.get("box"):
            b = a["box"]; d.rectangle([S(b[:2]), S(b[2:])], outline=(0,200,255), width=2)
    d.text((4,4), name + ("  EMPTY" if a is not None and not a.get("kpts") else ""), fill=(255,255,0))
    if out: im.save(out)
    return im
if __name__ == "__main__":
    import sys
    n = sys.argv[1]; sc = float(sys.argv[2]) if len(sys.argv) > 2 else 3
    crop = tuple(map(int, sys.argv[4:8])) if len(sys.argv) > 7 else None
    overlay(n, sc, sys.argv[3], crop)
