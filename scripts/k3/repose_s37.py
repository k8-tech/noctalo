"""K3 step 3.1: re-pose every noctalo22_v11m2 frame from its saved motion plan (no render) and label all 37 points.

The dataset was made by generator commit f627e72 (chunks 1-2: b33f4d5, same src/). The current branch changed src/motion.py and
src/gen_motion.py after that (v0.11m3), so the re-pose runs a copy of src/ in which those two files come from f627e72 and are
patched by patch_gen_motion.py (label pass + truth37 output). nocta_synth.py is the current one with the S37 extras; its 22 points
are unchanged by construction, and compare_s22() checks it on every frame (max diff < 0.5 px, same v).

  python scripts/k3/repose_s37.py run [--chunks 1,2] [--jobs 3]   # writes out/k3_repose/chunk_XX/truth37/*.json
  python scripts/k3/repose_s37.py check                           # S22 re-projection check -> out/k3_repose/check_s22.json
"""
import argparse, json, os, shutil, subprocess, sys, glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN_COMMIT = "f627e7252e4f0ffeaf647102027abe98d95e3654"
DS = ROOT / "datasets/noctalo22_v11m2"
OUT = ROOT / "out/k3_repose"
RT = OUT / "runtime"


def build_runtime():
    if RT.exists(): shutil.rmtree(RT)   # rebuilt every run (code copy only)
    (RT).mkdir(parents=True)
    shutil.copytree(ROOT / "src", RT / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("motion.py", "gen_motion.py"):
        (RT / "src" / f).write_text(subprocess.check_output(["git", "-C", str(ROOT), "show", f"{GEN_COMMIT}:src/{f}"], text=True))
    subprocess.check_call([sys.executable, str(ROOT / "scripts/k3/patch_gen_motion.py"), str(RT / "src/gen_motion.py")])
    os.symlink(ROOT / "assets", RT / "assets")
    # every other src file must equal the generator commit (nocta_synth.py: only the S37 additions)
    diff = subprocess.run(["git", "-C", str(ROOT), "diff", "--stat", GEN_COMMIT, "HEAD", "--", "src"], capture_output=True, text=True).stdout
    (OUT / "runtime_src_diff_vs_gen_commit.txt").write_text(diff)


def run_chunk(prov):
    d = json.loads(Path(prov).read_text()); argv = d["argv"]; ch = Path(argv[1]).name
    out = OUT / ch; out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(RT / "src/gen.py"), str(out), *argv[2:]]
    env = dict(os.environ, NOCTA_REPOSE37="1", NOCTA_KPT37="1")
    with open(OUT / f"{ch}.log", "w") as log:
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return ch, r.returncode


def compare_s22():
    """Re-projected S22 (truth37 points22) vs the stored YOLO labels of the dataset: max |dx|,|dy| in px and v agreement."""
    import numpy as np
    lab = {}
    for split in ("train", "val_iid", "val_ood"):
        for f in (DS / "labels" / split).glob("*.txt"):
            lab[f.stem] = (split, f)
    tr = {Path(p).stem: p for p in glob.glob(str(OUT / "chunk_*/truth37/*.json"))}
    rows, missing = [], sorted(set(lab) - set(tr))
    worst = (0.0, None); vmis = 0; n = 0
    for name, (split, f) in sorted(lab.items()):
        if name not in tr: continue
        a = np.array(f.read_text().split()[5:], float).reshape(-1, 3)
        t = json.loads(Path(tr[name]).read_text()); W, H = t["size"]
        b = np.array([[p["x"], p["y"], p["v"]] for p in t["points22"]], float)
        d = np.abs(a[:, :2] * [W, H] - b[:, :2]); d[(a[:, 2] == 0) & (b[:, 2] == 0)] = 0.0
        md = float(d.max()); n += 1
        vm = int((a[:, 2] != b[:, 2]).sum()); vmis += vm
        if md > worst[0]: worst = (md, name)
        rows.append(dict(image=name, split=split, max_px=round(md, 4), v_mismatch=vm))
    res = dict(frames_in_dataset=len(lab), frames_reposed=n, missing=missing, max_diff_px=round(worst[0], 4), worst=worst[1],
               v_mismatch_points=vmis, frames_over_0p5px=sum(r["max_px"] >= 0.5 for r in rows), passed=bool(n == len(lab) and worst[0] < 0.5 and vmis == 0))
    (OUT / "check_s22.json").write_text(json.dumps(dict(summary=res, frames=rows), indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "check"]); ap.add_argument("--chunks", default="all"); ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "run":
        build_runtime()
        provs = sorted(glob.glob(str(DS / "provenance/chunk_*_env_*.json")))
        if a.chunks != "all": provs = [p for p in provs if int(Path(p).name.split("_")[1]) in {int(c) for c in a.chunks.split(",")}]
        with ThreadPoolExecutor(a.jobs) as ex:
            for ch, rc in ex.map(run_chunk, provs): print(ch, "rc", rc, flush=True)
    else:
        print(json.dumps(compare_s22(), indent=1))
