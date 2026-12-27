"""Head close-ups of the rigged horse for a grid of head / neck / ear / jaw poses (the motion.py head layer), to find poses that deform
the face. python scripts/tools/head_sheet.py <out.jpg> [coat=isabelline] [views=front,side,top]
Each row is one pose (caption: neck pitch / yaw, head pitch / yaw, ears, jaw); each column one view. Day light, plain floor."""
import sys, os, random, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import numpy as np
from PIL import Image, ImageDraw
import nocta_synth as ns, coats, bpy
out = sys.argv[1]; coat = sys.argv[2] if len(sys.argv) > 2 else "isabelline"; views = (sys.argv[3] if len(sys.argv) > 3 else "front,side,top").split(",")
TW = TH = 300
POSES = [("rest walk", {}), ("np8 hp4", dict(neck=(8, 0, 0), head=(4, 0, 0))), ("np22 hp16", dict(neck=(22, 0, 0), head=(16, 0, 0))),
         ("np22 ny44 hy14", dict(neck=(22, 0, 44), head=(16, 0, 14))), ("np12 ny-44 hy-14", dict(neck=(12, 0, -44), head=(8, 0, -14))),
         ("np-6 hp2 (look cam)", dict(neck=(-6, 0, 30), head=(2, 0, 8))), ("sniff np86 sp32 hp34", {"neck": (54, 0, 10), "spine_fk.006": (32, 0, 0), "head": (34, 0, 0), "jaw": (1.6, 0, 0)}),
         ("lower np70 hp24", {"neck": (60, 0, 0), "spine_fk.006": (10, 0, 0), "head": (24, 0, 0)}),
         ("ears +32", {"neck": (12, 0, 0), "head": (8, 0, 0), "ear.L": (0, 0, 32), "ear.R": (0, 0, 32)}), ("ears +12", {"neck": (12, 0, 0), "head": (8, 0, 0), "ear.L": (0, 0, 12), "ear.R": (0, 0, 12)}), ("ears -12", {"neck": (12, 0, 0), "head": (8, 0, 0), "ear.L": (0, 0, -12), "ear.R": (0, 0, -12)}), ("ears rx20", {"neck": (12, 0, 0), "head": (8, 0, 0), "ear.L": (20, 0, 0), "ear.R": (20, 0, 0)}),
         ("ears -32", {"neck": (12, 0, 0), "head": (8, 0, 0), "ear.L": (0, 0, -32), "ear.R": (0, 0, -32)}),
         ("jaw 1.6", {"neck": (12, 0, 0), "head": (8, 0, 0), "jaw": (1.6, 0, 0)}), ("jaw 12", {"neck": (12, 0, 0), "head": (8, 0, 0), "jaw": (12, 0, 0)})]
if len(sys.argv) > 4: POSES = [p for p in POSES if p[0] in sys.argv[4].split("|")]
def look_for(c):
    lk = coats.sample(random.Random(3), coat=c, pattern="none", face="none", legs={k: "none" for k in coats.LEGS})
    lk.update(tone=1.0, mane=1.0, tail=1.0, mane_style="natural", tail_style="natural", mane_density=1.0, tail_density=1.0, sheen=0.5, scale=1.0, aniso=(1, 1, 1), rug=None, build="light")
    return lk
tiles = []
for cap, P in POSES:
    row = []
    for v in views:
        sc = ns.reset(); sc.render.resolution_x, sc.render.resolution_y = TW, TH; ns.set_resolution(TW, TH); sc.cycles.samples = 48
        ns.set_world(sc, (0.9, 0.92, 1.0), 1.0); fm = ns.mat("f", (0.55, 0.47, 0.34), 0.9)
        ld = bpy.data.lights.new("sun", 'SUN'); ld.energy = 2.6; lo = ns.link(bpy.data.objects.new("sun", ld)); lo.rotation_euler = (0.6, 0.3, 1.4)
        ns.box("f", (14, 14, .1), (0, 0, -.05), fm)
        lk = look_for(coat); h = ns.build_horse_rig("horse", scale=1.0, coat=lk["coat"], rug=None, look=lk)
        K = ns.pose_horse_rig(h, dict(P, _ik=True), (0, 0), 0.0)
        Pk = lambda n: np.array(K[n][:]); up = np.array([0, 0, 1.0])
        eyes = (Pk("l_eye") + Pk("r_eye")) / 2; fwd = Pk("nose") - eyes; fwd /= np.linalg.norm(fwd); left = np.cross(up, fwd); left /= np.linalg.norm(left)
        tg = (Pk("nose") + eyes) / 2
        cp = {"front": tg + fwd * 1.1 + up * 0.25, "side": tg + left * 1.2 + up * 0.1, "top": tg + up * 1.6 + fwd * 0.6 + left * 0.2, "cctv": tg + up * 1.3 + fwd * 1.3 + left * 0.3, "below": tg + fwd * 0.9 - up * 0.25}[v]
        ns.make_camera(sc, tuple(cp), tuple(tg), model="rectilinear", fov_deg=38)
        ns.render(sc, "out/_hs.png"); im = Image.open("out/_hs.png").convert("RGB"); row.append(im)
    tiles.append((cap, row))
sh = Image.new("RGB", (len(views) * TW, len(tiles) * TH), (20, 20, 20)); d = ImageDraw.Draw(sh)
for i, (cap, row) in enumerate(tiles):
    for j, im in enumerate(row): sh.paste(im, (j * TW, i * TH))
    d.rectangle((0, i * TH, 200, i * TH + 14), fill=(0, 0, 0)); d.text((3, i * TH + 1), cap, fill=(255, 255, 0))
sh.save(out, quality=90); print(out)
