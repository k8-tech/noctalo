"""Contact sheets: python sheet.py <dataset_dir> <out_prefix> [n=6] [cols=3]
Writes <out_prefix>_images.jpg (the frames the model sees, images/train) and <out_prefix>_overlay.jpg (labels drawn on the raw frame),
n frames spread evenly over the folder. Frames of 16:9 and 4:3 are padded to a common cell."""
import sys, glob, os, json
from PIL import Image, ImageDraw
d, pre = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 6; cols = int(sys.argv[4]) if len(sys.argv) > 4 else 3
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{d}/labels/train/*.txt"))
keys = (sys.argv[5] if len(sys.argv) > 5 else "pose,camera.mount,camera.lens,camera.aspect").split(",")
meta = {m["image"]: m for p in glob.glob(f"{d}/meta_*.json") for m in json.load(open(p))}
def val(m, k):
    for part in k.split("."): m = m.get(part) if isinstance(m, dict) else None
    return m
pick = []; seen = set()                      # greedy: each next frame adds the most values of the listed meta keys not shown yet
for _ in range(min(n, len(names))):
    best = max((nm for nm in names if nm not in pick), key=lambda nm: (sum((k, str(val(meta[nm], k))) not in seen for k in keys), -names.index(nm)))
    pick.append(best); seen |= {(k, str(val(meta[best], k))) for k in keys}
CW, CH = 640, 480
for kind, folder in (("images", "images/train"), ("overlay", "overlay")):
    rows = (len(pick) + cols - 1) // cols; sh = Image.new("RGB", (cols * CW // 1, rows * CH), (30, 30, 30))
    for i, nm in enumerate(pick):
        im = Image.open(f"{d}/{folder}/{nm}.jpg").convert("RGB")
        if kind == "overlay": im = im.resize((im.width // 2, im.height // 2))
        im.thumbnail((CW - 4, CH - 4)); sh.paste(im, ((i % cols) * CW + 2, (i // cols) * CH + 2))
    sh.save(f"{pre}_{kind}.jpg", quality=88)
print(pick)
