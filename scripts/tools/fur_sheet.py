"""Contact sheets of the fur (task 4).
   python fur_sheet.py states <out.jpg> [--views flank,front_legs] [--look bay]   one horse in every coat state (rows) and views (columns)
   python fur_sheet.py closeups <out.jpg> <dir>                                   the 6 close-ups of <dir> (closeup_*.png) with captions"""
import sys, os, random, time, json; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from PIL import Image, ImageDraw, ImageFont
import task4_render as tr, fur

FONT = next((f for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc") if os.path.exists(f)), None)
def font(n): return ImageFont.truetype(FONT, n) if FONT else ImageFont.load_default()

def label(im, text):
    d = ImageDraw.Draw(im); d.rectangle((0, 0, im.width, 22), fill=(0, 0, 0)); d.text((6, 2), text, fill=(255, 255, 255), font=font(14)); return im

def states_sheet(out, views, kind="bay", W=480, H=360, samples=32):
    rows = []
    for stn in fur.STATES:
        look = tr.make_look(kind, state=fur.sample_state(random.Random(3), force=stn)); row = []
        for v in views:
            r = tr.render_view(look, v, "out/_fs.png", W=W, H=H, samples=samples); im = Image.open("out/_fs.png").convert("RGB")
            row.append(label(im, "%s / %s   %.1fs" % (fur.STATES[stn]["ru"], v, r["render_s"])))
        rows.append(row)
    sh = Image.new("RGB", (W * len(views), H * len(rows)))
    for j, row in enumerate(rows):
        for i, im in enumerate(row): sh.paste(im, (i * W, j * H))
    sh.save(out, quality=90); print("wrote", out)

if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]; a = sys.argv[3:]
    opt = {x: a[i + 1] for i, x in enumerate(a) if x.startswith("--")}
    if mode == "states": states_sheet(out, (opt.get("--views") or "flank,front_legs").split(","), opt.get("--look", "bay"))
