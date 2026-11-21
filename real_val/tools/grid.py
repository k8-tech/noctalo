"""python grid.py <image> <out> [scale=2] [step=40] [x0 y0 x1 y1 crop in source px]
Enlarged frame with a labelled source-pixel coordinate grid (translucent lines)."""
import sys
from PIL import Image, ImageDraw
src, out = sys.argv[1], sys.argv[2]
sc = float(sys.argv[3]) if len(sys.argv) > 3 else 2
step = int(sys.argv[4]) if len(sys.argv) > 4 else 40
im = Image.open(src).convert("RGB")
x0, y0, x1, y1 = (map(int, sys.argv[5:9]) if len(sys.argv) > 8 else (0, 0, *im.size))
im = im.crop((x0, y0, x1, y1)).resize((int((x1-x0)*sc), int((y1-y0)*sc)), Image.LANCZOS).convert("RGBA")
ov = Image.new("RGBA", im.size, (0,0,0,0)); d = ImageDraw.Draw(ov)
for x in range((x0//step+1)*step, x1, step):
    X = (x-x0)*sc; d.line([(X,0),(X,im.height)], fill=(255,255,0,110), width=1); d.text((X+2,2), str(x), fill=(255,255,0,255))
for y in range((y0//step+1)*step, y1, step):
    Y = (y-y0)*sc; d.line([(0,Y),(im.width,Y)], fill=(0,255,255,110), width=1); d.text((2,Y+2), str(y), fill=(0,255,255,255))
Image.alpha_composite(im, ov).convert("RGB").save(out)
