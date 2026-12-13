"""Motion review sheet of one v0.11m series: python scripts/tools/motion_sheet.py <gen_out> <series> <out.jpg> [--cols 10] [--h 220] [--sub raw]
Every frame cropped around the horse (GT box of the whole series, so the crops share one frame of reference and the body path is visible),
GT skeleton drawn thin, hooves coloured by the plan: red = planted (weight-bearing), orange = resting on the toe, cyan = swinging / pawing.
Caption: time, activity, hooves on the ground, mean key point displacement vs the previous frame (px of a 1920 px frame)."""
import sys, glob, json
from PIL import Image, ImageDraw
a = sys.argv[1:]; opt = {}
for k in ("--cols", "--h", "--sub"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
src, sid, dst = a; cols = int(opt.get("--cols", 10)); TH = int(opt.get("--h", 220)); sub = opt.get("--sub", "raw")
meta = {}
for f in glob.glob(f"{src}/meta_*.json"):
    for m in json.load(open(f)): meta[m["image"]] = m
fr = sorted(n for n, m in meta.items() if m.get("series") == sid)
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
SK = [(2,0),(2,1),(0,1),(0,17),(1,18),(17,3),(18,3),(2,3),(3,19),(19,20),(20,4),(4,21),(19,5),(5,6),(6,7),(19,8),(8,9),(9,10),(20,11),(11,12),(12,13),(20,14),(14,15),(15,16)]
HK = {"LF": 7, "RF": 10, "LH": 13, "RH": 16}
tr = {n: json.load(open(glob.glob(f"{src}/truth/{n}.json")[0])) for n in fr}
xs = [p["x"] for n in fr for p in tr[n]["points"] if p["x"] is not None]; ys = [p["y"] for n in fr for p in tr[n]["points"] if p["y"] is not None]
x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); pad = 0.12 * max(x1 - x0, y1 - y0); x0 -= pad; x1 += pad; y0 -= pad; y1 += pad
S = TH / (y1 - y0); TW = int((x1 - x0) * S)
rows = (len(fr) + cols - 1) // cols; sheet = Image.new("RGB", (cols * TW, rows * (TH + 16)), (20, 20, 20)); d0 = ImageDraw.Draw(sheet)
for i, n in enumerate(fr):
    im = Image.open(glob.glob(f"{src}/{sub}/*/{n}.jpg")[0]).convert("RGB")
    c = im.crop((int(x0), int(y0), int(x1), int(y1))).resize((TW, TH)); d = ImageDraw.Draw(c); P = tr[n]["points"]; m = meta[n]
    q = lambda j: ((P[j]["x"] - x0) * S, (P[j]["y"] - y0) * S)
    for u, v in SK:
        if P[u]["x"] is not None and P[v]["x"] is not None: d.line([q(u), q(v)], fill=(255, 255, 0) if P[u]["v"] and P[v]["v"] else (120, 120, 120), width=1)
    for h, j in HK.items():
        ft = m.get("feet", {}).get(h, {}); col = (255, 40, 40) if ft.get("planted") else (255, 160, 0) if ft.get("toe_rest") else (0, 220, 255)
        x, y = q(j); d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=col)
    X, Y = (i % cols) * TW, (i // cols) * (TH + 16); sheet.paste(c, (X, Y))
    d0.text((X + 3, Y + TH + 2), f"{m['t']:.1f}s {m.get('activity')} s{m.get('support')} d{m.get('mean_kpt_disp_px1920') or 0:.0f}", fill=(255, 255, 255))
sheet.save(dst, quality=88); print(dst, len(fr))
