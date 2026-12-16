"""QA sheet of the APTv2 category-3 ('horse') boxes that sit in non-horse videos (datasets/ext_real_v1/aptv2_nonhorse_video_boxes.csv).
  python scripts/k3/sheet_nonhorse.py [--n 16]"""
import csv, random, sys
from pathlib import Path
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "datasets/ext_real_v1"
rows = list(csv.DictReader(open(D / "aptv2_nonhorse_video_boxes.csv")))
by = {}
for r in rows: by.setdefault(r["folder"], []).append(r)
rnd = random.Random(0); n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 16
pick = []
for f, rs in sorted(by.items()): pick += rnd.sample(rs, min(len(rs), max(1, n * len(rs) // len(rows))))
pick = pick[:n]; T = 320; cols = 4
sh = Image.new("RGB", (cols * T, ((len(pick) + cols - 1) // cols) * T), (0, 0, 0))
for i, r in enumerate(pick):
    im = Image.open(ROOT / "data/external/aptv2/unpacked/APTv2/data" / r["source_image"]).convert("RGB")
    x, y, w, h = [float(v) for v in r["box"].strip("[]").split(",")]; m = 0.15
    c = im.crop((int(max(0, x - m * w)), int(max(0, y - m * h)), int(min(im.width, x + w * (1 + m))), int(min(im.height, y + h * (1 + m)))))
    d = ImageDraw.Draw(c); d.rectangle([m * w if x - m * w > 0 else x, m * h if y - m * h > 0 else y, (m * w if x - m * w > 0 else x) + w, (m * h if y - m * h > 0 else y) + h], outline=(0, 255, 0), width=3)
    c.thumbnail((T, T - 14)); t = Image.new("RGB", (T, T), (0, 0, 0)); t.paste(c, (0, 14))
    ImageDraw.Draw(t).text((2, 1), f"{r['folder']} {r['image']}", fill=(255, 255, 0)); sh.paste(t, ((i % cols) * T, (i // cols) * T))
out = D / "qa/qa_aptv2_nonhorse_video_boxes.jpg"; sh.save(out, quality=85); print(out, {f: len(v) for f, v in by.items()})
