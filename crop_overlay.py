"""Overlays of partial-view frames with the reason of every hidden point: python crop_overlay.py <dataset_dir> <out_dir> [per_kind=6]
For each crop kind a sheet <out_dir>/overlay_<kind>.jpg (per_kind frames) and the single overlays in <out_dir>/single/.
The frame sits in the middle of a dark canvas, so that points outside the frame are drawn at their true coordinates (from truth/<frame>.json),
with the pixel coordinates in the caption. Colour = why the point is not visible; the zone (painted area) is darkened; green = box of the label."""
import sys, os, json, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
d, out = sys.argv[1], sys.argv[2]; PER = int(sys.argv[3]) if len(sys.argv) > 3 else 6
os.makedirs(f"{out}/single", exist_ok=True)
SK = [(2,0),(2,1),(0,1),(0,17),(1,18),(17,3),(18,3),(2,3),(3,19),(19,20),(20,4),(4,21),(19,5),(5,6),(6,7),(19,8),(8,9),(9,10),
      (20,11),(11,12),(12,13),(20,14),(14,15),(15,16)]
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus",
       "r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
RU = dict(out_of_frame="вне кадра", zone="зона (серая заливка)", own_body="своё тело", wall="стена/дверь/перегородка/кормушка", human="человек", other_horse="другая лошадь", visible="видна")
SHORT = dict(out_of_frame="вне кадра", zone="зона", own_body="своё тело", wall="стена", human="человек", other_horse="др. лошадь", visible="")
COL = dict(visible=(255, 60, 60), out_of_frame=(255, 255, 255), zone=(190, 110, 255), own_body=(255, 150, 30), wall=(0, 220, 255), human=(60, 235, 80), other_horse=(255, 235, 0))
KIND_RU = dict(frame_edge="лошадь за краем кадра", wall="закрыта стеной, дверью, перегородкой, кормушкой", human="закрыта человеком", other_horse="закрыта другой лошадью",
               close_camera="камера близко, лошадь не помещается", zone_edge="часть лошади за границей зоны денника")
ORDER = list(KIND_RU)
def font(sz):
    for f in ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if os.path.exists(f): return ImageFont.truetype(f, sz)
    return ImageFont.load_default()
S = 1.5; PAD = 120
F1, F2, F3 = font(15), font(13), font(17)

def render(name, meta):
    t = json.load(open(f"{d}/truth/{name}.json")); W, H = t["size"]
    raw = Image.open(f"{d}/raw/train/{name}.jpg").convert("RGB"); mk = np.asarray(Image.open(f"{d}/masks/train/{name}.png")) > 0
    a = np.asarray(raw).astype(np.float32); a[~mk] = a[~mk] * 0.35 + np.array([114, 114, 114]) * 0.65         # the painted area, as the model sees it
    P = t["points"]; xs = [p["x"] for p in P if p["x"] is not None] + [t["box"][0], t["box"][2]]; ys = [p["y"] for p in P if p["y"] is not None] + [t["box"][1], t["box"][3]]
    rx0, rx1 = max(min(xs) - 60, -PAD * 2), min(max(xs) + 60, W + PAD * 2); ry0, ry1 = max(min(ys) - 50, -PAD * 2), min(max(ys) + 50, H + PAD * 2)
    if rx1 - rx0 < 380: c_ = (rx0 + rx1) / 2; rx0, rx1 = c_ - 190, c_ + 190
    if ry1 - ry0 < 260: c_ = (ry0 + ry1) / 2; ry0, ry1 = c_ - 130, c_ + 130
    S = min(1100 / (rx1 - rx0), 3.5); cw, ch = int((rx1 - rx0) * S), int((ry1 - ry0) * S) + 110
    cv = Image.new("RGB", (cw, ch), (28, 28, 34)); fr = Image.fromarray(a.astype(np.uint8)).resize((int(W * S), int(H * S)))
    ox, oy = int(-rx0 * S), int(-ry0 * S) + 34; cv.paste(fr, (ox, oy)); dr = ImageDraw.Draw(cv)
    dr.rectangle([ox - 1, oy - 1, ox + int(W * S), oy + int(H * S)], outline=(120, 120, 130), width=2)
    X = lambda x: ox + x * S; Y = lambda y: oy + y * S
    x1, y1, x2, y2 = t["box"]; dr.rectangle([X(x1), Y(y1), X(x2), Y(y2)], outline=(0, 255, 0), width=2)
    clamp = lambda x, y: (min(max(x, 6), cw - 6), min(max(y, 40), ch - 112))
    for a_, b_ in SK:                                           # skeleton at the true coordinates
        pa, pb = P[a_], P[b_]
        if pa["x"] is None or pb["x"] is None: continue
        dr.line([*clamp(X(pa["x"]), Y(pa["y"])), *clamp(X(pb["x"]), Y(pb["y"]))], fill=(110, 110, 70), width=1)
    placed = []; notes = []
    def put(txt, x, y, col):
        for dx, dy in ((9, -8), (9, 8), (9, -24), (9, 24), (-9, -8), (-9, 10), (9, -40), (9, 40), (-9, -26), (-9, 28)):
            w = dr.textlength(txt, font=F2); bx = x + dx - (w if dx < 0 else 0); by = y + dy
            r = (bx, by, bx + w, by + 15)
            if r[0] < 2 or r[2] > cw - 2 or r[1] < 36 or r[3] > ch - 108: continue
            if any(not (r[2] < q[0] or r[0] > q[2] or r[3] < q[1] or r[1] > q[3]) for q in placed): continue
            placed.append(r); dr.text((bx, by), txt, fill=col, font=F2, stroke_width=2, stroke_fill=(0, 0, 0)); return
        dr.text((x + 9, y - 8), txt, fill=col, font=F2, stroke_width=2, stroke_fill=(0, 0, 0))
    cnt = {}
    for p in P:
        r = p["reason"]; cnt[r] = cnt.get(r, 0) + 1; col = COL[r]
        if p["x"] is None: notes.append(f"{p['name']}: не проецируется линзой ({SHORT[r]})"); continue
        x, y = X(p["x"]), Y(p["y"]); cx, cy = clamp(x, y); off = (cx, cy) != (x, y)
        if r == "out_of_frame":
            dr.line([cx - 5, cy - 5, cx + 5, cy + 5], fill=col, width=3); dr.line([cx - 5, cy + 5, cx + 5, cy - 5], fill=col, width=3)
            put(f"{p['name']} · {SHORT[r]} ({p['x']:.0f}, {p['y']:.0f})", cx, cy, col)
        else:
            dr.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=col, outline=(255, 255, 255)); put(p["name"] + (f" · {SHORT[r]}" if r != "visible" else ""), cx, cy, col)
    c = meta.get("crop") or {}
    title = f"{name}   {KIND_RU.get(c.get('kind'), '')}" + (f"   [{c['sub']}]" if c.get("sub") else "") + (f"   [{c['group']}]" if c.get("group") else "")
    dr.text((10, 8), title, fill=(255, 255, 255), font=F3)
    lx = 10; ly = ch - 100
    for r in ("visible", "out_of_frame", "zone", "own_body", "wall", "human", "other_horse"):
        dr.ellipse([lx, ly + 3, lx + 11, ly + 14], fill=COL[r]); s = f"{RU[r]}: {cnt.get(r, 0)}"; dr.text((lx + 16, ly), s, fill=(235, 235, 235), font=F2); lx += 24 + int(dr.textlength(s, font=F2))
        if lx > cw - 200: lx = 10; ly += 18
    if notes: dr.text((10, ch - 22), "; ".join(notes)[:150], fill=(255, 200, 120), font=F2)
    return cv

meta = {m["image"]: m for p in sorted(glob.glob(f"{d}/meta_*.json")) for m in json.load(open(p))}
for kind in ORDER:
    names = sorted(n for n, m in meta.items() if (m.get("crop") or {}).get("kind") == kind)
    if not names: continue
    sel = [names[int(round(k * (len(names) - 1) / max(1, min(PER, len(names)) - 1)))] for k in range(min(PER, len(names)))] if len(names) > 1 else names
    sel = list(dict.fromkeys(sel)); ims = []
    for nm in sel:
        im = render(nm, meta[nm]); im.save(f"{out}/single/{kind}_{nm}.jpg", quality=90); ims.append(im)
    cols = 1 if len(ims) == 1 else 2; rows = (len(ims) + cols - 1) // cols; cw, ch = ims[0].size; cw = max(i.width for i in ims); ch = max(i.height for i in ims)
    sh = Image.new("RGB", (cols * cw, rows * ch), (28, 28, 34))
    for k, im in enumerate(ims): sh.paste(im, ((k % cols) * cw, (k // cols) * ch))
    sh.save(f"{out}/overlay_{kind}.jpg", quality=88); print(kind, len(names), "frames, sheet of", len(ims))
