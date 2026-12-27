"""Sheet of the head close-ups of one clip (gen.py NOCTA_HEADCAM=1 writes <out>/headcam/<frame>.png, scene-linear look):
python scripts/tools/headcam_sheet.py <headcam_dir> <series> <out.jpg> [--cols 8] [--w 240]
Each tile is auto-levelled (99.5th percentile -> white, gamma 2.2) so dark night frames are readable."""
import sys, os, glob
import numpy as np
from PIL import Image, ImageDraw
a = sys.argv[1:]; opt = {}
for k in ("--cols", "--w"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
src, sid, out = a[:3]; cols = int(opt.get("--cols", 8)); W = int(opt.get("--w", 240))
fs = sorted(glob.glob(f"{src}/{sid}_f*.png"))
if not fs: sys.exit(f"no head close-ups for {sid}")
def lev(im):
    x = np.asarray(im.convert("RGB")).astype(float); hi = np.percentile(x, 99.5) + 1e-6
    return Image.fromarray((np.clip(x / hi, 0, 1) ** (1 / 2.2) * 255).astype("uint8"))
rows = (len(fs) + cols - 1) // cols; sh = Image.new("RGB", (cols * W, rows * W), (20, 20, 20)); d = ImageDraw.Draw(sh)
for i, f in enumerate(fs):
    x, y = (i % cols) * W, (i // cols) * W; sh.paste(lev(Image.open(f)).resize((W, W), Image.LANCZOS), (x, y))
    d.rectangle((x, y, x + 46, y + 12), fill=(0, 0, 0)); d.text((x + 2, y), os.path.basename(f)[-8:-4], fill=(255, 255, 0))
sh.save(out, quality=88); print(out, len(fs))
