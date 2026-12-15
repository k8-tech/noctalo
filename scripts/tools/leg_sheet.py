"""Close-up leg contact sheet of one series: every frame cropped around the legs (box of the leg key points + margin), upscaled,
with the leg skeleton drawn thin (shoulder-carpus-hoof, stifle-hock-hoof) so stretched / bent-back segments are easy to see.
python scripts/tools/leg_sheet.py <images_glob> <truth_root> <series> <out.jpg> [--cols 8] [--h 220] [--skel 1] [--title TEXT]
  images_glob: e.g. "out/v11m/chunk_03/raw/*.jpg" or "datasets/noctalo22_v11m/images/*/*.jpg"; truth_root: folder searched recursively
  for <frame>.json (gen.py truth format). Caption: frame, max leg bone stretch and worst joint from meta legqa if present."""
import sys, os, glob, json
from PIL import Image, ImageDraw
a = sys.argv[1:]; opt = {}
for k in ("--cols", "--h", "--skel", "--title", "--meta"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
img_glob, troot, sid, out = a[:4]; cols = int(opt.get("--cols", 8)); TH = int(opt.get("--h", 220)); skel = opt.get("--skel", "1") == "1"
LEG = ["l_shoulder", "r_shoulder", "l_carpus", "r_carpus", "l_front_hoof", "r_front_hoof", "l_stifle", "r_stifle", "l_hock", "r_hock", "l_hind_hoof", "r_hind_hoof"]
CH = [("l_shoulder", "l_carpus", (255, 80, 80)), ("l_carpus", "l_front_hoof", (255, 80, 80)), ("r_shoulder", "r_carpus", (80, 160, 255)), ("r_carpus", "r_front_hoof", (80, 160, 255)),
      ("l_stifle", "l_hock", (255, 200, 60)), ("l_hock", "l_hind_hoof", (255, 200, 60)), ("r_stifle", "r_hock", (80, 255, 160)), ("r_hock", "r_hind_hoof", (80, 255, 160))]
truth = {os.path.basename(p)[:-5]: p for p in glob.glob(f"{troot}/**/{sid}_f*.json", recursive=True)}
meta = {}
for mp in ([opt["--meta"]] if "--meta" in opt else []):
    for m in json.load(open(mp)):
        if m.get("series") == sid: meta[m["image"]] = m
files = sorted(f for f in glob.glob(img_glob) if os.path.basename(f).startswith(sid + "_f"))
tiles = []
for f in files:
    name = os.path.splitext(os.path.basename(f))[0]
    if name not in truth: continue
    T = json.load(open(truth[name])); P = {p["name"]: (p["x"], p["y"]) for p in T["points"]}
    im = Image.open(f).convert("RGB"); sx = im.width / T["size"][0]
    xs = [P[k][0] * sx for k in LEG if k in P]; ys = [P[k][1] * sx for k in LEG if k in P]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); m = 0.18 * max(x1 - x0, y1 - y0) + 8
    box = (int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(im.width, x1 + m)), int(min(im.height, y1 + m)))
    c = im.crop(box); k = TH / c.height; c = c.resize((max(1, int(c.width * k)), TH), Image.LANCZOS); d = ImageDraw.Draw(c)
    if skel:
        for p, q, col in CH:
            if p in P and q in P:
                d.line([((P[p][0] * sx - box[0]) * k, (P[p][1] * sx - box[1]) * k), ((P[q][0] * sx - box[0]) * k, (P[q][1] * sx - box[1]) * k)], fill=col, width=1)
    lq = meta.get(name, {}).get("legqa"); cap = name[-4:]
    if lq: cap += f" st{lq['max_stretch'] * 100:.1f}%"
    d.rectangle((0, 0, c.width, 13), fill=(0, 0, 0)); d.text((3, 1), cap, fill=(255, 255, 0)); tiles.append(c)
if not tiles: sys.exit(f"no frames for {sid}")
W = max(t.width for t in tiles); rows = (len(tiles) + cols - 1) // cols; top = 18 if "--title" in opt else 0
sh = Image.new("RGB", (cols * W, rows * TH + top), (25, 25, 25)); d = ImageDraw.Draw(sh)
if top: d.text((4, 3), opt["--title"], fill=(255, 255, 255))
for i, t in enumerate(tiles): sh.paste(t, ((i % cols) * W + (W - t.width) // 2, (i // cols) * TH + top))
sh.save(out, quality=90); print(out, len(tiles), "frames")
