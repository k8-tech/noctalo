"""Compare synthetic frames with real ones: python compare_real.py <real_dir> <synthetic_dir/images/train> [out_prefix]
Per image: mean brightness, contrast (std), sharpness (variance of the Laplacian), sensor noise (std of the high-pass residual in flat
areas), colourfulness (mean saturation), share of grey frames (IR night), share of clipped pixels. Prints medians and 10-90% ranges
for both sets side by side, and writes <out_prefix>_sheet.jpg with random frames of both sets for looking at."""
import sys, glob, os, random
import numpy as np
from PIL import Image, ImageFilter
real, syn = sys.argv[1], sys.argv[2]; pre = sys.argv[3] if len(sys.argv) > 3 else "compare"
def files(d): return sorted(f for e in ("jpg", "jpeg", "png") for f in glob.glob(f"{d}/**/*.{e}", recursive=True))
def stats(f):
    im = Image.open(f).convert("RGB"); g = np.asarray(im.convert("L")).astype(float); hsv = np.asarray(im.convert("HSV")).astype(float)
    lap = np.abs(g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    hp = g - np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(2))).astype(float); flat = lap < np.quantile(lap, 0.3)
    fl = np.zeros_like(g, dtype=bool); fl[1:-1, 1:-1] = flat
    return dict(brightness=g.mean(), contrast=g.std(), sharpness=lap.var(), noise=hp[fl].std() if fl.any() else 0, saturation=hsv[..., 1].mean(),
                grey=float(hsv[..., 1].mean() < 12), clipped=float(((g < 3) | (g > 252)).mean()), width=im.width, height=im.height)
R, S = files(real), files(syn)
if not R or not S: sys.exit(f"no images: real {len(R)}, synthetic {len(S)}")
A = [stats(f) for f in R]; B = [stats(f) for f in S]
print(f"real: {len(A)} images, synthetic: {len(B)} images")
print(f"{'metric':<12}{'real median':>13}{'(10-90%)':>20}{'synthetic median':>19}{'(10-90%)':>20}")
for k in ("brightness", "contrast", "sharpness", "noise", "saturation", "clipped", "grey"):
    a = np.array([x[k] for x in A]); b = np.array([x[k] for x in B]); f = lambda v: f"{np.median(v):.3g}"; r = lambda v: f"({np.quantile(v, .1):.3g}-{np.quantile(v, .9):.3g})"
    print(f"{k:<12}{f(a):>13}{r(a):>20}{f(b):>19}{r(b):>20}")
print("sizes real:", sorted({(x['width'], x['height']) for x in A})[:6], " synthetic:", sorted({(x['width'], x['height']) for x in B})[:6])
rnd = random.Random(1); pick = [rnd.choice(R) for _ in range(6)] + [rnd.choice(S) for _ in range(6)]
sh = Image.new("RGB", (3 * 480, 4 * 360))
for i, f in enumerate(pick):
    im = Image.open(f).convert("RGB"); im.thumbnail((476, 356)); sh.paste(im, ((i % 3) * 480, (i // 3) * 360))
sh.save(f"{pre}_sheet.jpg", quality=88); print("top 6 real, bottom 6 synthetic ->", f"{pre}_sheet.jpg")
