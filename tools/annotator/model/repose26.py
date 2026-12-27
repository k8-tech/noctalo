"""Exact 26-point labels for the synthetic v12 clips, geometry only (no render): python tools/annotator/model/repose26.py [jobs]
A copy of src/ gets the extra anatomy points (crest_mid, muzzle_tip, 4 toes) bound on the rig; gen.py then re-poses every
saved motion plan (NOCTA_REPOSE37=1) and writes out/anno26_synth/chunk_XX/truth37/*.json."""
import glob, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT / "out/anno26_synth"; RT = OUT / "runtime"
if RT.exists(): shutil.rmtree(RT)
shutil.copytree(ROOT / "src", RT / "src", ignore=shutil.ignore_patterns("__pycache__")); os.symlink(ROOT / "assets", RT / "assets")

def sub(f, old, new):
    p = RT / "src" / f; t = p.read_text(); assert t.count(old) == 1, (f, old); p.write_text(t.replace(old, new))

sub("nocta_synth.py", '    for k, (c, verts, w) in S.items(): B[k] = dict(kind="surf"', '''    y0 = (head("DEF-ear.L").y + head("DEF-ear.R").y) / 2; y1 = head("DEF-shoulder.L").y
    p = drop(0, (y0 + y1) / 2); S["crest_mid"] = (p, *near(p))
    best = None
    for z in np.arange(nz - 0.14 * u, nz + 0.01 * u, 0.004 * u):
        h = bvh.ray_cast(Vector((0, -10, z)), Vector((0, 1, 0)))[0]
        if h is not None and (best is None or h.y < best.y): best = h
    S["muzzle_tip"] = (best, *near(best))
    hoof_ = slot.get("horse_hooves")
    for s_ in ("l", "r"):
        for leg, hb in (("front", "DEF-f_hoof."), ("hind", "DEF-r_hoof.")):
            hp = head(hb + s_.upper())
            ev = [i for i, mm in enumerate(vmat) if hoof_ in mm and (co[i] - hp).length < 0.25 * u]
            zmin = min(co[i].z for i in ev)
            low = sorted([i for i in ev if co[i].z < zmin + 0.02 * u], key=lambda i: co[i].y)[:3]
            p = bvh.find_nearest(sum((co[i] for i in low), Vector()) / len(low))[0]; S[s_ + "_" + leg + "_toe"] = (p, *near(p))
    for k, (c, verts, w) in S.items(): B[k] = dict(kind="surf"''')
sub("nocta_synth.py", '"l_hind_heel", "r_hind_heel", "throat", "mid_back"]',
    '"l_hind_heel", "r_hind_heel", "throat", "mid_back",\n             "crest_mid", "muzzle_tip", "l_front_toe", "r_front_toe", "l_hind_toe", "r_hind_toe"]')

ENV = dict(os.environ, NOCTA_RUG_P="0", NOCTA_PLAIN_COAT="1", NOCTA_NOSEFIX="1", NOCTA_COAT_SAT="0.8", NOCTA_HEAD_TAU="0.3",
           NOCTA_KPT37="1", NOCTA_REPOSE37="1")

def run(plan):
    n = int(Path(plan).stem.split("_")[1]); d = OUT / f"chunk_{n:02d}"; d.mkdir(parents=True, exist_ok=True)
    with open(d / "gen.log", "w") as log:
        rc = subprocess.run([sys.executable, str(RT / "src/gen.py"), str(d), "1", str(5100 + n), "--features", "all,stalls", "--stall-share", "1",
                             "--lighting", "1", "--cctv", "1", "--mild", "1", "--motion", plan], cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    print(Path(plan).stem, "rc", rc, len(list((d / "truth37").glob("*.json"))), "frames", flush=True)

with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
    list(ex.map(run, sorted(glob.glob(str(ROOT / "out/v12_plans/chunks/chunk_*.json")))))
