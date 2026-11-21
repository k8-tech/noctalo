"""Material preview: python mattest.py <out.jpg>  -> one tile per wall style and per floor style, seen from a fixed camera."""
import sys, os, random; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nocta_synth as ns, variety as vr, bpy
from PIL import Image, ImageDraw
out = sys.argv[1]; tiles = []
ns.set_resolution(480, 360)
for kind, styles in (("wall", vr.WALLS), ("floor", vr.FLOORS)):
    for st in styles:
        sc = ns.reset(); ns.set_world(sc, (0.9, 0.92, 1.0), 1.0); sc.cycles.samples = 16
        rng = random.Random(hash(st) % 1000)
        ld = bpy.data.lights.new("sun", 'SUN'); ld.energy = 2.5; lo = ns.link(bpy.data.objects.new("sun", ld)); lo.rotation_euler = (0.7, 0.2, 0.5)
        if kind == "wall":
            m = vr.wall_material("w", st, "x", rng); ns.box("w", (4, .06, 2.5), (0, 0, 1.25), m)
            ns.box("f", (8, 8, .1), (0, 0, -.05), ns.mat("f", (0.5, 0.4, 0.3), 0.9)); cam = ns.make_camera(sc, (0, -2.2, 1.3), (0, 0, 1.1), model="rectilinear", fov_deg=90)
        else:
            m = vr.floor_material(st, rng); ns.box("f", (8, 8, .1), (0, 0, -.05), m)
            cam = ns.make_camera(sc, (0, -0.2, 3.0), (0, 0.5, 0.0), model="rectilinear", fov_deg=90)
        ns.render(sc, "out/_mt.png"); im = Image.open("out/_mt.png").convert("RGB"); ImageDraw.Draw(im).text((6, 6), f"{kind}: {st}", fill=(255, 255, 0)); tiles.append(im)
cols = 3; rows = (len(tiles) + cols - 1) // cols; sh = Image.new("RGB", (cols * 480, rows * 360))
for i, t in enumerate(tiles): sh.paste(t, ((i % cols) * 480, (i // cols) * 360))
sh.save(out, quality=90)
