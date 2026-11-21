"""Pilot dataset in resumable chunks.
python run_pilot.py [--out out/pilot] [--total 2000] [--chunk 500] [--workers 4]
Chunk k uses seed 10*(k+1) (gen.py draws scenes from seed*1000+try, so seeds 10 apart never overlap). A chunk renders into
<out>/_parts/s<seed>, and only when gen.py finishes with all frames are the files moved into <out> and meta_<seed>.json written.
A chunk is done iff <out>/meta_<seed>.json exists; re-running the script skips done chunks and redoes the interrupted ones
from scratch (same seed, same frames). Ctrl-C / kill is safe."""
import sys, os, json, shutil, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/pilot"); ap.add_argument("--total", type=int, default=2000)
ap.add_argument("--chunk", type=int, default=500); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seeds", type=int, nargs="*"); a = ap.parse_args()
OUT = os.path.join(HERE, a.out); os.makedirs(OUT, exist_ok=True)
seeds = a.seeds or [10 * (k + 1) for k in range(a.total // a.chunk)]
SUB = ("images/train", "raw/train", "masks/train", "labels/train", "overlay")

def done(seed): return os.path.exists(f"{OUT}/meta_{seed:02d}.json")

def run(seed):
    if done(seed): print(f"seed {seed}: already done", flush=True); return
    part = f"{OUT}/_parts/s{seed}"; shutil.rmtree(part, ignore_errors=True)
    print(f"seed {seed}: start", flush=True)
    with open(f"{OUT}/gen_{seed:02d}.log", "w") as lg:
        r = subprocess.run([sys.executable, os.path.join(HERE, "gen.py"), part, str(a.chunk), str(seed)], stdout=lg, stderr=subprocess.STDOUT, cwd=HERE)
    meta = f"{part}/meta_{seed:02d}.json"
    if r.returncode != 0 or not os.path.exists(meta): print(f"seed {seed}: FAILED rc={r.returncode}", flush=True); return
    if len(json.load(open(meta))) != a.chunk: print(f"seed {seed}: incomplete", flush=True); return
    for d in SUB:
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
        for f in os.listdir(f"{part}/{d}"): os.replace(f"{part}/{d}/{f}", f"{OUT}/{d}/{f}")
    os.replace(meta, f"{OUT}/meta_{seed:02d}.json")            # last: marks the chunk as done
    shutil.rmtree(part, ignore_errors=True); print(f"seed {seed}: done", flush=True)

with ThreadPoolExecutor(a.workers) as ex: list(ex.map(run, seeds))
print("ALL DONE" if all(done(s) for s in seeds) else "SOME CHUNKS MISSING - run again", flush=True)
