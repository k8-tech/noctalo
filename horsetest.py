"""Preview of horse looks: python horsetest.py <out.jpg> [n=9] [seed] -> n horses, side/3-4 view, standing."""
import sys, os, random; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nocta_synth as ns, variety as vr, bpy, math
from PIL import Image, ImageDraw
out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 9; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
ns.COATS.update(vr.COATS_EXT); ns.set_resolution(480, 360); tiles = []
for i in range(n):
    rng = random.Random(seed * 100 + i); look = vr.horse_look(rng)
    sc = ns.reset(); ns.set_world(sc, (0.9, 0.92, 1.0), 1.0); sc.cycles.samples = 24
    ld = bpy.data.lights.new("sun", 'SUN'); ld.energy = 2.5; lo = ns.link(bpy.data.objects.new("sun", ld)); lo.rotation_euler = (0.6, 0.3, 0.8 + i)
    ns.box("f", (12, 12, .1), (0, 0, -.05), ns.mat("f", (0.55, 0.45, 0.3), 0.9))
    h = ns.build_horse_rig("horse", scale=look["scale"], coat=look["coat"], rug=look["rug"], look=look)
    K = ns.pose_horse_rig(h, ns.pose_dict("standing", rng), (0, 0), rng.uniform(0.3, 0.9))
    cam = ns.make_camera(sc, (2.6, -3.2, 1.7), (0, 0, 1.0), model="rectilinear", fov_deg=60)
    ns.render(sc, "out/_ht.png"); im = Image.open("out/_ht.png").convert("RGB")
    ImageDraw.Draw(im).text((5, 5), f"{look['build']} {look['coat']} {look['pattern']} face={look['face']} mane{look['mane']} tail{look['tail']}", fill=(0, 0, 0)); ImageDraw.Draw(im).text((5, 18), f"legs={list(look['legs'].values())} rug={(look['rug'] or {}).get('part')}/{(look['rug'] or {}).get('pattern')}", fill=(0, 0, 0)); tiles.append(im)
cols = 3; rows = (len(tiles) + cols - 1) // cols; sh = Image.new("RGB", (cols * 480, rows * 360))
for i, t in enumerate(tiles): sh.paste(t, ((i % cols) * 480, (i // cols) * 360))
sh.save(out, quality=90)
