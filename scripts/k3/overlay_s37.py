"""Overlay sheet of S37 labels on v11m2 frames: all 37 points with their names (red = left, blue = right, yellow = midline;
filled = v2, ring = v1, x = v0 with a true position), the 15 extras drawn larger. Frames upscaled x2 for legibility.
  python scripts/k3/overlay_s37.py out/k3_repose/sheet_s37.jpg [--frames a,b,...] [--n 12] [--seed 0] [--crop 1]
"""
import argparse, glob, json, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "datasets/noctalo22_v11m2"
EXTRA = {"neck_base", "l_elbow", "r_elbow", "l_tuber_coxae", "r_tuber_coxae", "l_hind_fetlock", "r_hind_fetlock",
         "l_front_fetlock", "r_front_fetlock", "l_ischium", "r_ischium", "l_hind_heel", "r_hind_heel", "throat", "mid_back"}
SHORT = {"tuber_coxae": "tc", "front_fetlock": "ffet", "hind_fetlock": "hfet", "hind_heel": "heel", "front_hoof": "fhoof",
         "hind_hoof": "hhoof", "shoulder": "shl", "carpus": "carp", "stifle": "stif", "ischium": "isch"}


def short(n):
    for a, b in SHORT.items(): n = n.replace(a, b)
    return n


def font(sz):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try: return ImageFont.truetype(f, sz)
        except OSError: pass
    return ImageFont.load_default()


def tile(name, tr, S=2, crop=True):
    split = next(s for s in ("train", "val_iid", "val_ood") if (DS / "images" / s / f"{name}.jpg").exists())
    im = Image.open(DS / "images" / split / f"{name}.jpg").convert("RGB")
    im = im.resize((im.width * S, im.height * S), Image.LANCZOS); d = ImageDraw.Draw(im); f = font(11); fb = font(13)
    pts = [(p, False) for p in tr["points22"]] + [(p, True) for p in tr["extra"]]
    xs = [p["x"] * S for p, _ in pts if p["v"] > 0]; ys = [p["y"] * S for p, _ in pts if p["v"] > 0]
    for p, ex in pts:
        if p["v"] == 0: continue
        c = (255, 60, 60) if p["name"].startswith("l_") else (70, 140, 255) if p["name"].startswith("r_") else (255, 220, 0)
        x, y = p["x"] * S, p["y"] * S; r = 5 if ex else 3
        if p["v"] == 2: d.ellipse([x - r, y - r, x + r, y + r], fill=c, outline=(0, 0, 0))
        else: d.ellipse([x - r, y - r, x + r, y + r], outline=c, width=2)
        t = short(p["name"]); ft = fb if ex else f
        d.text((x + r + 2, y - 7), t, fill=c if ex else (230, 230, 230), font=ft, stroke_width=2, stroke_fill=(0, 0, 0))
    if crop and xs:
        m = 60; box = (max(0, min(xs) - m), max(0, min(ys) - m), min(im.width, max(xs) + m), min(im.height, max(ys) + m))
        im = im.crop(tuple(int(b) for b in box))
    d = ImageDraw.Draw(im); d.text((4, 4), f"{name} {tr.get('activity', '')}", fill=(255, 255, 255), font=fb, stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def sheet(names, out, cols=3, cell=(620, 470), crop=True):
    tr = {Path(p).stem: json.loads(Path(p).read_text()) for p in glob.glob(str(ROOT / "out/k3_repose/chunk_*/truth37/*.json"))}
    rows = (len(names) + cols - 1) // cols; W_, H_ = cell
    sh = Image.new("RGB", (cols * W_, rows * H_), (20, 20, 20))
    for i, n in enumerate(names):
        t = tile(n, tr[n], crop=crop); t.thumbnail(cell)
        sh.paste(t, ((i % cols) * W_ + (W_ - t.width) // 2, (i // cols) * H_ + (H_ - t.height) // 2))
    sh.save(out, quality=90); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--frames", default=None); ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--crop", type=int, default=1)
    a = ap.parse_args()
    if a.frames: names = a.frames.split(",")
    else:
        allf = sorted(Path(p).stem for p in glob.glob(str(ROOT / "out/k3_repose/chunk_*/truth37/*.json")))
        series = sorted({n.split("_f")[0] for n in allf}); rng = random.Random(a.seed); pick = rng.sample(series, min(a.n, len(series)))
        names = [rng.choice([n for n in allf if n.startswith(s + "_")]) for s in sorted(pick)]
        while len(names) < a.n: names.append(rng.choice(allf))
    print(sheet(names, a.out, crop=bool(a.crop)), names)
