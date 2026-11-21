"""Do mane / tail / forelock strands enter the box and the visibility test?   python check_hair_bbox.py [n=12]
For n random horses (long mane and tail, random pose and camera): box from vertices + strand points (what label_horse returns), the same box
WITHOUT the strand points, and the pixel box (alpha pass, the reference). Prints how far each one is from the pixels and how many strand
points of the final render lie outside the box."""
import sys, os, random, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nocta_synth as ns, variety as vr, coats, bpy

def run(n=12):
    rows = []
    for i in range(n):
        rng = random.Random(100 + i); look = vr.horse_look(rng); look.update(mane=1.5, tail=1.3, mane_style="natural", tail_style="natural", mane_density=1.0, tail_density=1.0, rug=None)
        sc = ns.reset(); ns.set_resolution(640, 480); sc.cycles.samples = 16; ns.set_world(sc, (0.8, 0.85, 1), 1.0)
        ns.box("f", (14, 14, .1), (0, 0, -.05), ns.mat("f", (0.5, 0.42, 0.3), 0.9))
        ld = bpy.data.lights.new("sun", 'SUN'); ld.energy = 3; ns.link(bpy.data.objects.new("sun", ld)).rotation_euler = (0.6, 0.3, 1 + i)
        h = ns.build_horse_rig("horse", scale=look["scale"], coat=look["coat"], rug=None, look=look)
        kind = ["standing", "eating", "sternal", "lateral_l", "standing", "eating"][i % 6]
        K = ns.pose_horse_rig(h, ns.pose_dict(kind, rng), (0, 0), rng.uniform(0, 6.28))
        ang = rng.uniform(0, 6.28); cp = (3.2 * np.cos(ang), 3.2 * np.sin(ang), rng.uniform(1.4, 2.6)); cam = ns.make_camera(sc, cp, (0, 0, 0.9), model="rectilinear", fov_deg=70)
        bpy.context.view_layer.update(); lab = ns.label_horse(sc, cam, h, K)
        pb = ns.pixel_box(sc, h, "out/_a.png", samples=32)
        inf = ns.INFO[h]; keep = inf["hair_pts"]; inf["hair_pts"] = np.zeros((0, 3)); lab0 = ns.label_horse(sc, cam, h, K); inf["hair_pts"] = keep
        pts = inf["hair"].P.reshape(-1, 3); uv = np.array([ns.project(cam, p) or (-1e9, -1e9) for p in pts[::7]])
        x1, y1, x2, y2 = pb; tol = 2.0
        inside = ((uv[:, 0] >= x1 - tol) & (uv[:, 0] <= x2 + tol) & (uv[:, 1] >= y1 - tol) & (uv[:, 1] <= y2 + tol)) | (uv[:, 0] < -1e8) | (uv[:, 0] < 0) | (uv[:, 0] >= ns.W) | (uv[:, 1] < 0) | (uv[:, 1] >= ns.H)
        d = lambda b: np.abs(np.array(b) - np.array(pb)).max()
        rows.append((kind, d(lab["box"]), d(lab0["box"]), float(inside.mean())))
        print("%-10s with hair %.1f px   without hair %.1f px   strand points inside pixel box %.1f%%" % (kind, rows[-1][1], rows[-1][2], 100 * rows[-1][3]), flush=True)
    a = np.array([r[1:] for r in rows]); print("MEAN with %.2f px (max %.1f), without %.2f px (max %.1f), strand points inside %.1f%%" % (a[:, 0].mean(), a[:, 0].max(), a[:, 1].mean(), a[:, 1].max(), 100 * a[:, 2].mean()))
if __name__ == "__main__": run(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
