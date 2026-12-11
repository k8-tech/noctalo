"""Check that project() matches the Cycles render for EVERY lens model: bright spheres at known points, centroid of the blob in the
render against the projection. One run covers the lens models, frame aspect ratios and camera mounts of variety.py.
python calib.py            all combinations (exit code 1 if any lens model exceeds 0.5 px)
python calib.py fisheye    only one lens ("fisheye", "wide" or "cctv")"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nocta_synth as ns, variety as vr, numpy as np, bpy, random
from PIL import Image
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TOL = 0.5

def run(lens, aspect, mount, fov=None, seed=0, barrel=None):
    rng = random.Random(seed); ns.set_resolution(*vr.ASPECTS[aspect])
    sc = ns.reset(); ns.set_world(sc, (0, 0, 0), 0.0); sc.cycles.samples = 8; sc.cycles.use_denoising = False
    spec = vr.camera_spec(rng, mount, lens, aspect)
    if fov: spec["fov"] = fov
    if barrel is not None: spec["barrel"] = barrel
    size = 3.6; cam = vr.build_camera(sc, rng, size, spec); em = ns.mat("em", (1, 1, 1), emit=50)
    cp = np.array(cam.location); pts = []
    for i in range(4000):                                             # random world points that land inside the frame, well spread over it
        p = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(0, 2.5)); uv = ns.project(cam, p)
        if uv is None or not (12 <= uv[0] < ns.W - 12 and 12 <= uv[1] < ns.H - 12): continue
        cell = (int(uv[0] // (ns.W / 6)), int(uv[1] // (ns.H / 4)))
        if any(abs(uv[0] - q[2][0]) < 20 and abs(uv[1] - q[2][1]) < 20 for q in pts): continue   # blobs closer than the centroid window would mix
        if sum(1 for q in pts if q[1] == cell) < 1: pts.append((p, cell, uv))
        if len(pts) >= 24: break
    for i, (p, _c, _uv) in enumerate(pts): ns.sphere(f"s{i}", 0.008 * float(np.linalg.norm(np.array(p) - cp)), p, em)
    path = f"{HERE}/out/calib_{lens}_{aspect.replace(':', 'x')}_{mount}.png"; os.makedirs(f"{HERE}/out", exist_ok=True)
    ns.render(sc, path); im = np.asarray(Image.open(path).convert("L")).astype(float); errs = []
    for p, _c, uv in pts:
        x0, y0 = int(round(uv[0])), int(round(uv[1])); R = 9; win = im[y0-R:y0+R+1, x0-R:x0+R+1]
        win = np.where(win > 0.25 * win.max(), win, 0)
        if win.sum() < 50: errs.append(99.0); continue
        yy, xx = np.mgrid[y0-R:y0+R+1, x0-R:x0+R+1]
        cx, cy = (win * xx).sum() / win.sum() + 0.5, (win * yy).sum() / win.sum() + 0.5
        errs.append(float(np.hypot(cx - uv[0], cy - uv[1])))
    return spec, errs

if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None; allerr = {}; e_all = []
    print(f"{'lens':<9}{'fov/f':>8}{'aspect':>7}{'mount':>8}{'points':>7}{'max px':>8}{'mean px':>9}")
    for lens in vr.LENSES + ("cctv",):
        if only and lens != only: continue
        for aspect in vr.ASPECTS:
            for mount in vr.MOUNTS:
                for fov, barrel in (((90, None), (120, None)) if lens == "wide" else ((85, .25), (112, .7), (100, .45)) if lens == "cctv" else ((None, None),)):
                    spec, e = run(lens, aspect, mount, fov, seed=len(allerr) + len(e_all), barrel=barrel); e_all.extend(e)
                    allerr.setdefault(lens, []).extend(e)
                    print(f"{lens:<9}{(str(spec['fov'])+'°') if lens != 'fisheye' else str(spec['f'])+' mm':>8}{aspect:>7}{mount:>8}{len(e):>7}{max(e):>8.2f}{sum(e)/len(e):>9.2f}", flush=True)
    bad = False
    for lens, e in allerr.items():
        print(f"LENS {lens}: points {len(e)}, max {max(e):.2f} px, mean {sum(e)/len(e):.2f} px ->", "OK" if max(e) <= TOL else "FAIL"); bad |= max(e) > TOL
    sys.exit(1 if bad else 0)
