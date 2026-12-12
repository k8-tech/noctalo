"""Contact sheets of a gen.py output folder: python scripts/tools/contact_sheet.py <gen_out> <out_prefix> [--sub raw|overlay|images] [--cols 5] [--per 25] [--w 384]
[--series seq_06] (frames of one series in order, captioned with time and clip). Writes <out_prefix>_01.jpg, _02.jpg ..."""
import sys, os, glob, json
from PIL import Image, ImageDraw
a = sys.argv[1:]; opt = {}
for k in ("--sub", "--cols", "--per", "--w", "--series"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
src, pre = a[0], a[1]; sub = opt.get("--sub", "raw"); cols = int(opt.get("--cols", 5)); per = int(opt.get("--per", 25)); W = int(opt.get("--w", 384))
meta = {}
for f in glob.glob(f"{src}/meta_*.json"):
    for m in json.load(open(f)): meta[m["image"]] = m
files = sorted(glob.glob(f"{src}/{sub}/*/*.jpg")) or sorted(glob.glob(f"{src}/{sub}/*.jpg"))
if "--series" in opt: files = [f for f in files if os.path.basename(f).startswith(opt["--series"])]
def cap(name):
    m = meta.get(name, {})
    if "series" in m: return f"t={m['t']:.1f}s {m.get('clip')} [{m.get('behaviour')}]"
    return f"{name[-4:]} {m.get('behaviour')} {str(m.get('pose'))[:34]}"
for p in range(0, len(files), per):
    chunk = files[p:p + per]; ims = []
    for f in chunk:
        im = Image.open(f).convert("RGB"); H = int(W * im.height / im.width); im = im.resize((W, H)); d = ImageDraw.Draw(im)
        t = cap(os.path.splitext(os.path.basename(f))[0]); d.rectangle((0, H - 16, W, H), fill=(0, 0, 0)); d.text((4, H - 14), t, fill=(255, 255, 0)); ims.append(im)
    H = max(i.height for i in ims); rows = (len(ims) + cols - 1) // cols; sh = Image.new("RGB", (cols * W, rows * H), (20, 20, 20))
    for i, im in enumerate(ims): sh.paste(im, ((i % cols) * W, (i // cols) * H))
    sh.save(f"{pre}_{p // per + 1:02d}.jpg", quality=88); print(f"{pre}_{p // per + 1:02d}.jpg", len(chunk))
