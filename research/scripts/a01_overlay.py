"""Draw YOLO-pose 22-kpt labels on images (raw real frame + model input) into one sheet. Usage: a01_overlay.py <out.jpg> <img:label> ..."""
import sys, numpy as np
from PIL import Image, ImageDraw
SK = [(2,0),(2,1),(0,17),(1,18),(17,3),(18,3),(2,3),(3,19),(19,20),(20,4),(4,21),(19,5),(5,6),(6,7),(19,8),(8,9),(9,10),(20,11),(11,12),(12,13),(20,14),(14,15),(15,16)]
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_sh","l_carp","l_fh","r_sh","r_carp","r_fh","l_stif","l_hock","l_hh","r_stif","r_hock","r_hh","l_ear","r_ear","withers","croup","tail_tip"]
tiles = []
for arg in sys.argv[2:]:
    ip, lp = arg.split(":"); im = Image.open(ip).convert("RGB"); w, h = im.size; im = im.resize((w * 2, h * 2)); d = ImageDraw.Draw(im)
    t = open(lp).read().split()
    if len(t) >= 71:
        v = np.array(t[:71], float); b = v[1:5]; kp = v[5:].reshape(22, 3)
        d.rectangle([(b[0] - b[2] / 2) * w * 2, (b[1] - b[3] / 2) * h * 2, (b[0] + b[2] / 2) * w * 2, (b[1] + b[3] / 2) * h * 2], outline=(0, 255, 0), width=2)
        for a, c in SK:
            if kp[a, 2] > 0 and kp[c, 2] > 0: d.line([kp[a, 0] * w * 2, kp[a, 1] * h * 2, kp[c, 0] * w * 2, kp[c, 1] * h * 2], fill=(255, 255, 0), width=1)
        for j in range(22):
            if kp[j, 2] > 0:
                x, y = kp[j, 0] * w * 2, kp[j, 1] * h * 2; col = (255, 40, 40) if KPT[j].startswith("l_") else (40, 140, 255) if KPT[j].startswith("r_") else (255, 255, 255)
                d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col if kp[j, 2] == 2 else None, outline=col, width=2); d.text((x + 5, y - 5), KPT[j], fill=col)
    d.text((6, 6), ip.split("/")[-1], fill=(255, 255, 0)); tiles.append(im)
W = max(t.size[0] for t in tiles); H = sum(t.size[1] for t in tiles)
sheet = Image.new("RGB", (W, H)); y = 0
for t in tiles: sheet.paste(t, (0, y)); y += t.size[1]
sheet.save(sys.argv[1], quality=88)
