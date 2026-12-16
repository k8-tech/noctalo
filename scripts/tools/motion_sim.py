"""Planner-only test of src/motion.py without Blender: python scripts/tools/motion_sim.py <fixture.pkl> [--seeds 20] [--fps 8] [--secs 12] [--script walk:4,turn_haunch:1.4,...]
The fixture comes from gen.py with NOCTA_MDUMP=<path> (hoof homes, footprint, stall walls of a real scene). Reports per seed: share of
frames per activity, body path length (m) and in box lengths, mean walking speed, frames with both fores / both hinds in the air,
lap track size. Leg QA needs the rig: use gen.py --dry 1 (NOCTA_MDIAG=1 for high-fps checks) for that."""
import sys, os, pickle, math, collections, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import numpy as np, motion as mo
a = sys.argv[1:]; opt = {}
for k in ("--seeds", "--fps", "--secs", "--script"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
D = pickle.load(open(a[0], "rb")); mo.K_SCALE[0] = D["k_scale"]
E = [(np.array(p0), np.array(n)) for p0, n in D["core_edges"]]
def fits(xy, m):
    if xy is None: return True
    return bool(np.min([(xy - p0) @ n for p0, n in E], axis=0).min() >= m)
fps = float(opt.get("--fps", 8)); secs = float(opt.get("--secs", 12)); nf = int(round(fps * secs))
script = [[k, float(v)] for k, v in (x.split(":") for x in opt["--script"].split(","))] if "--script" in opt else D["spec"].get("script")
box = D["box"]; blen = max(box[2], box[3]); rows = []
for sd in range(int(opt.get("--seeds", 20))):
    MP = mo.plan(random.Random(f"sim:{sd}"), nf, fps, D["homes"], D["foot2d"], fits, box, cam_xy=D["cam_xy"], script=script)
    if not isinstance(MP, dict): rows.append(None); print(sd, "REJECT", MP); continue
    F = MP["frames"]; act = collections.Counter(f["activity"] for f in F); B = np.array([f["body"][:2] for f in F])
    path = float(np.hypot(*np.diff(B, axis=0).T).sum())
    pair = sum(1 for f in F if (f["feet"]["LF"]["phase"] != "stance" and f["feet"]["RF"]["phase"] != "stance") or (f["feet"]["LH"]["phase"] != "stance" and f["feet"]["RH"]["phase"] != "stance"))
    r = dict(walk=act["walk"] / nf, turn=(act["turn_haunch"] + act["turn_fore"]) / nf, path=path, boxlen=path / blen, pair=pair, P=MP["params"]); rows.append(r)
    print(sd, "brake", round(mo.DIAG["brake"] / mo.DIAG["steps"], 2), dict(mo.DIAG["brake_by"]), f"walk {r['walk']:.2f} turn {r['turn']:.2f} path {path:.2f} m = {r['boxlen']:.2f} box lengths, both-in-air frames {pair}", MP["params"].get("lap_track_D"), MP["params"].get("lap_track_len"), MP["params"]["v_walk"])
ok = [r for r in rows if r]
print(f"OK {len(ok)}/{len(rows)}  median walk share {np.median([r['walk'] for r in ok]):.2f}  median path {np.median([r['path'] for r in ok]):.2f} m "
      f"({np.median([r['boxlen'] for r in ok]):.2f} box lengths, box {blen:.2f} m)  max both-in-air {max(r['pair'] for r in ok)}")
