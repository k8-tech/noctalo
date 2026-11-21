"""python wsheet.py out n1 n2 n3 n4 [x0 y0 x1 y1] -> 2x2 gridded crops of day_wyze frames (source-pixel labels every 20px)"""
import sys, os
from PIL import Image, ImageDraw
out = sys.argv[1]; ns = [int(x) for x in sys.argv[2:6]]
x0, y0, x1, y1 = (map(int, sys.argv[6:10]) if len(sys.argv) > 9 else (240, 150, 600, 340)); sc = 2.8
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tiles = []
for n in ns:
    im = Image.open(f"{R}/images/val/day_wyze_{n:03d}.jpg").convert("RGBA").crop((x0,y0,x1,y1)); im = im.resize((int(im.width*sc), int(im.height*sc)), Image.LANCZOS)
    ov = Image.new("RGBA", im.size, (0,0,0,0)); d = ImageDraw.Draw(ov)
    for x in range((x0//20+1)*20, x1, 20): X=(x-x0)*sc; d.line([(X,0),(X,im.height)], fill=(255,255,0,90)); d.text((X+2,2), str(x), fill=(255,255,0,255))
    for y in range((y0//20+1)*20, y1, 20): Y=(y-y0)*sc; d.line([(0,Y),(im.width,Y)], fill=(0,255,255,90)); d.text((2,Y+2), str(y), fill=(0,255,255,255))
    d.text((im.width-70, 4), f"#{n:03d}", fill=(255,80,80,255)); tiles.append(Image.alpha_composite(im, ov).convert("RGB"))
W, H = tiles[0].size; sh = Image.new("RGB", (W*2, H*2))
for i, t in enumerate(tiles): sh.paste(t, ((i%2)*W, (i//2)*H))
sh.save(out)
