"""K3 ladder summary: ONE compact markdown block from runs/k3_eval/*.json (scripts/k3/eval_k3.py), short enough for chat.

  python scripts/k3/summarize.py [--eval runs/k3_eval] [--runs-only | --means-only] [--set real_cctv]

Table 1 (per run) and table 2 (mean ± std over seeds per variant), same columns:
  real CCTV (76 stall frames): found, C@.05/.1/.2 (C points the model predicts; n = how many), core7@.1, own@.1, hoof@.1
  ext test C@.1 (APTv2 / Animal-Pose / Horse-30 test split) | syn val C@.1 (v11m2) | Mu C@.1 (Mu 2020, 1,000) |
  walk C@.1 (rendered walk demo) | wyze det / jit (unlabelled Wyze clip: detection rate, jitter in % of box diagonal)
Values are fractions (".512" = 51.2 %). Missing = "–".
"""
import argparse, glob, json, statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["A", "B", "C", "D", "E", "F", "G", "H_common_synreal", "H_real", "H_syn"]
SHORT = {"H_common_synreal": "H_synreal"}


def f3(x): return "–" if x is None else f"{x:.3f}".lstrip("0") if x < 1 else "1.00"


def cols(r):
    s = r["sets"]; g = lambda k, m="ALL": s.get(k, {}).get(m, {})
    rc = g("real_cctv"); wy = s.get("wyze_clip", {}).get("_series", {}).get("wyze_clip", {})
    walk = g("demo_walk")
    return [rc.get("found"), rc.get("C_pck05"), rc.get("C_pck10"), rc.get("C_pck20"), rc.get("core7_pck10"), rc.get("own_pck10"), rc.get("hoof_pck10"),
            g("ext_real_test").get("C_pck10"), g("syn_val").get("C_pck10"), g("mu2020_test").get("C_pck10"), walk.get("C_pck10"),
            wy.get("det_rate"), (wy.get("jitter_diag") * 100 if wy.get("jitter_diag") is not None else None)]


HDR = ["found", "C@.05", "C@.1", "C@.2", "core7@.1", "own@.1", "hoof@.1", "ext C@.1", "syn C@.1", "Mu C@.1", "walk C@.1", "wyze det", "wyze jit%"]


def fmt(i, x):
    if x is None: return "–"
    return f"{x:.2f}" if i == 12 else f3(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", default=str(ROOT / "runs/k3_eval"))
    ap.add_argument("--runs-only", action="store_true"); ap.add_argument("--means-only", action="store_true")
    a = ap.parse_args()
    R = [json.load(open(p)) for p in sorted(glob.glob(f"{a.eval}/*.json"))]
    R.sort(key=lambda r: (ORDER.index(r["variant"]) if r["variant"] in ORDER else 99, r["seed"]))
    if not R: print("no eval json in", a.eval); return
    L = ["real CCTV = 76 labelled stall frames; C = 11 common points (n = how many the model predicts); core7 = nose+hooves+hocks; "
         "own = all GT points the model predicts; jit% = frame-to-frame jitter, % of box diagonal."]
    nC = {r["variant"]: r["sets"].get("real_cctv", {}).get("ALL", {}).get("C_n_points") for r in R}
    if not a.means_only:
        L += ["", "| run | nC | " + " | ".join(HDR) + " |", "|---|---|" + "---|" * len(HDR)]
        for r in R:
            L.append(f"| {SHORT.get(r['variant'], r['variant'])}_s{r['seed']} | {nC[r['variant']]} | " + " | ".join(fmt(i, x) for i, x in enumerate(cols(r))) + " |")
    if not a.runs_only:
        by = defaultdict(list)
        for r in R: by[r["variant"]].append(cols(r))
        L += ["", "| variant | seeds | " + " | ".join(HDR) + " |", "|---|---|" + "---|" * len(HDR)]
        for X, rows in by.items():
            cells = []
            for i in range(len(HDR)):
                v = [row[i] for row in rows if row[i] is not None]
                if not v: cells.append("–")
                elif len(v) == 1: cells.append(fmt(i, v[0]))
                else: cells.append(f"{fmt(i, st.mean(v))}±{fmt(i, st.stdev(v))}")
            L.append(f"| {SHORT.get(X, X)} | {len(rows)} | " + " | ".join(cells) + " |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
