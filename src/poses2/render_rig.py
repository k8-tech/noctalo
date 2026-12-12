"""Рендер поз на риге из assets/horse-rigged.blend.
  python poses2/render_rig.py library out.png [names|group:lie]  — все базовые позы (или выбранные)
  python poses2/render_rig.py variation out.png    — 12 кадров разброса вокруг одной позы
"""
import sys, os, math, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import nocta_synth as ns, bpy
from PIL import Image, ImageDraw, ImageFont
FONT = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 15)
from poses2 import horse_skel as hs, base_poses as bp, sampler
from poses2.rig_map import to_rig

TW, TH = 480, 360


def setup():
    sc = ns.reset(); ns.set_resolution(TW, TH); ns.set_world(sc, (0.9, 0.92, 1.0), 1.0); sc.cycles.samples = 24
    ld = bpy.data.lights.new("sun", 'SUN'); ld.energy = 2.5; lo = ns.link(bpy.data.objects.new("sun", ld)); lo.rotation_euler = (0.6, 0.3, 1.2)
    ns.box("f", (14, 14, .1), (0, 0, -.05), ns.mat("f", (0.55, 0.45, 0.3), 0.9))
    ns.build_horse_rig("horse", scale=1.0, coat="bay")
    ns.make_camera(sc, (3.4, -4.2, 2.3), (0.15, 0, 0.75), model="rectilinear", fov_deg=64)
    return sc


def shot(sc, P, meta, yaw=0.5, path="/tmp/_rig.png"):
    ns.pose_horse_rig("horse", to_rig(P, meta), (0, 0), yaw)
    ns.render(sc, path); return Image.open(path).convert("RGB")


def sheet(tiles, out, cols):
    rows = (len(tiles) + cols - 1) // cols; sh = Image.new("RGB", (cols * TW, rows * TH), (255, 255, 255))
    for i, (im, cap, ok) in enumerate(tiles):
        d = ImageDraw.Draw(im); d.text((6, 4), cap, fill=(0, 90, 0) if ok else (180, 0, 0), font=FONT); sh.paste(im, ((i % cols) * TW, (i // cols) * TH))
    sh.save(out, quality=90)


def main(what, out):
    sc = setup(); tmp = os.path.join(os.path.dirname(out) or ".", "_rig_tmp.png"); tiles = []
    if what == "library":
        only = sys.argv[3].split(",") if len(sys.argv) > 3 else None          # optional: comma-separated pose names (or a group: group:lie)
        names = [n for n in bp.ORDER if not only or n in only or f"group:{bp.POSES[n][1].group}" in only]
        for i, n in enumerate(names, 1):
            d, m = bp.POSES[n]; f, P, root, info = hs.solve(d, m); bad = hs.check(f, P, m, info)
            tiles.append((shot(sc, P, m, path=tmp), f"{i}. {m.label}", not bad)); print(i, n, flush=True)
        sheet(tiles, out, 6)
    else:
        base = sys.argv[3] if len(sys.argv) > 3 else "stand_rest_hind"; rng = random.Random(7); k = 0
        while k < 12:
            f, m, bad, rec = sampler.sample_one(rng, base=base, p_interp=0.0, yaw=0.0)
            if bad: continue
            k += 1; tiles.append((shot(sc, rec["dofs"], m, path=tmp), f"отклонение {k}", True))
        sheet(tiles, out, 4)
    if os.path.exists(tmp): os.remove(tmp)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
