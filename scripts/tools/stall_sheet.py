"""One frame per stall preset on a contact sheet: python stall_sheet.py <dataset_dir> <out_prefix> [cols=5] [folder=images/train]
Writes <out_prefix>_images.jpg (the frames the model sees) and <out_prefix>_overlay.jpg (labels on the raw frame, half size), the first frame of each
preset in the order of the preset numbers, with the number and name under each cell. Presets that are not in the folder are skipped."""
import sys, glob, os, json
from PIL import Image, ImageDraw
d, pre = sys.argv[1], sys.argv[2]; cols = int(sys.argv[3]) if len(sys.argv) > 3 else 5
meta = [m for p in sorted(glob.glob(f"{d}/meta_*.json")) for m in json.load(open(p))]
first = {}
for m in meta: first.setdefault(m.get("stall_preset", 0), m)
CW, CH, CAP = 480, 360, 22
for kind, folder in (("images", "images/train"), ("overlay", "overlay")):
    ids = sorted(first)
    if kind == "overlay" and len(ids) > 12: ids = [ids[round(k * (len(ids) - 1) / 11)] for k in range(12)]       # 12 overlay cells spread over the presets
    rows = (len(ids) + cols - 1) // cols; sh = Image.new("RGB", (cols * CW, rows * (CH + CAP)), (24, 24, 24)); dr = ImageDraw.Draw(sh)
    for k, pid in enumerate(ids):
        m = first[pid]; im = Image.open(f"{d}/{folder}/{m['image']}.jpg").convert("RGB"); im.thumbnail((CW - 4, CH - 4))
        x, y = (k % cols) * CW, (k // cols) * (CH + CAP); sh.paste(im, (x + 2, y + 2)); dr.text((x + 6, y + CH + 4), f"{pid:02d} {m['stall_name']}  [{m['camera']['mount']}/{m['camera']['lens']}]", fill=(235, 235, 235))
    sh.save(f"{pre}_{kind}.jpg", quality=88)
print(sorted(first))
