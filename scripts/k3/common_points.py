"""K3-H step 1: the common keypoint set C (points labelled in EVERY source) and its label counts.

  .venv/bin/python scripts/k3/common_points.py        # -> configs/schema_common.json, research/k3_common_points.{md,json}

Sources: external real (datasets/ext_real_v1/instances.jsonl, default B-F filter: APTv2 non-horse boxes dropped; Horse-30
near side = horse's RIGHT), Mu 2020 synthetic (data/external/mu2020_synthetic_horse, 10,000 frames, mapped with
configs/keypoint_maps_external.json + configs/schema_candidates.json per_source_maps) and NOCTALO v11m2 (labels_S37).

Rule for C (all three must hold; candidates = the 37 master points):
  1. presence: every real source and Mu 2020 define the point. A left/right pair also passes when a source that labels
     ONE side of the body by design (Horse-30: near side only) defines only its near-side member; the far member stays
     masked (v = 3) for that source;
  2. definition agreement: the source->NOCTALO mapping is marked approx/check in at most ONE annotation scheme
     (AP-10K and APTv2 share one scheme); points whose meaning differs between several datasets are left out;
  3. NOCTALO synthetic labels exist (all 37 do).
Alternatives reported with counts: C14 (C + tail_base + both stifles; the brief called it "C13"; needs Horse-30 and Mu 2020 out: neither has tail_base)
and C15 (C + stifles + elbows: presence passes, rule 2 fails).
"""
import glob, json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SC = json.loads((ROOT / "configs/schema_candidates.json").read_text())
KM = json.loads((ROOT / "configs/keypoint_maps_external.json").read_text())
S37 = SC["sets"]["S37_master"]["names"]
S22 = SC["sets"]["S22_current"]["names"]
REAL = ["aptv2", "ap10k", "animal_pose", "horse30"]
ONE_SIDED = {"horse30"}                      # labels the near (right) side only, by design
SCHEME = {"aptv2": "ap10k", "ap10k": "ap10k", "animal_pose": "animal_pose", "horse30": "horse30", "mu2020": "mu2020"}
MU_DIR = ROOT / "data/external/mu2020_synthetic_horse/unpacked/horse_combineds5r5_texture"


def pair_of(n):
    return ("r_" + n[2:]) if n.startswith("l_") else ("l_" + n[2:]) if n.startswith("r_") else None


def quality(src, name):
    """'exact' | 'approx' | 'check' of the src -> NOCTALO mapping of point `name` (None = not mapped)."""
    i = S37.index(name)
    if i < 22:
        key = {"aptv2": "ap10k", "mu2020": "mu2020_tigdog18"}.get(src, src)
        e = KM[key]
        if e["map"].get(str(i)) is None: return None
        q = e.get("quality", {}).get(str(i), "exact")
        return "approx" if q.startswith("approx") else "check" if q.startswith("check") else "exact"
    key = {"aptv2": "ap10k_aptv2", "ap10k": "ap10k_aptv2", "mu2020": "mu2020_tigdog18"}.get(src, src)
    v = SC["per_source_maps"].get(key, {}).get(name)
    if v is None: return None
    q = v[1] if isinstance(v, list) else "exact"
    return "approx" if q.startswith("approx") else "check" if q.startswith("check") else "exact"


def real_counts():
    n = Counter(); d = defaultdict(Counter); vis = defaultdict(Counter)
    for line in open(ROOT / "datasets/ext_real_v1/instances.jsonl"):
        i = json.loads(line)
        if i["drop_default"]: continue
        s = i["source"]; n[s] += 1
        for k, nm in enumerate(S37):
            d[s][nm] += i["mask37"][k]; vis[s][nm] += int(i["mask37"][k] and i["kp37"][k][2] > 0)
    return n, d, vis


def mu_counts():
    """Mu 2020: S37 name -> (x, y, v) per frame via the TigDog vertex map; returns counts and the per-frame points."""
    e = KM["mu2020_tigdog18"]; src = e["source"]; vidx = e["vertex_idx"]
    m = {S37[int(k)]: v for k, v in e["map"].items() if v is not None}
    for nm, v in SC["per_source_maps"]["mu2020_tigdog18"].items():
        if nm in S37 and S37.index(nm) >= 22 and v is not None:
            m[nm] = src.index(v[0] if isinstance(v, list) else v)
    files = sorted(glob.glob(str(MU_DIR / "*_kpts.npy")))
    vis = Counter()
    for f in files:
        a = np.load(f, allow_pickle=False)[vidx]
        for nm, j in m.items():
            x, y, vv = a[j]
            vis[nm] += int(0 <= x < 640 and 0 <= y < 480)
    return len(files), {nm: len(files) for nm in m}, vis, m


def syn_counts():
    n = 0; vis = Counter()
    for f in glob.glob(str(ROOT / "datasets/noctalo22_v11m2/labels_S37/*/*.txt")):
        for line in open(f):
            t = line.split()
            if len(t) < 5 + 37 * 3: continue
            n += 1; kp = np.array(t[5:5 + 111], float).reshape(37, 3)
            for k, nm in enumerate(S37): vis[nm] += int(kp[k, 2] > 0)
    return n, vis


def main():
    rn, rd, rv = real_counts()
    mn, md, mv, mumap = mu_counts()
    sn, sv = syn_counts()
    srcs = REAL + ["mu2020"]
    N = dict(rn); N["mu2020"] = mn
    D = {s: rd[s] for s in REAL}; D["mu2020"] = Counter(md)
    V = {s: rv[s] for s in REAL}; V["mu2020"] = mv

    def defined(s, nm): return D[s][nm] == N[s] and N[s] > 0

    rows, C = [], []
    for nm in S37:
        p = pair_of(nm)
        pres = []
        for s in srcs:
            ok = defined(s, nm)
            if not ok and s in ONE_SIDED and p is not None and defined(s, p): ok = "far-side masked"
            pres.append(ok)
        q = {s: quality(s, nm) for s in srcs}
        bad_schemes = sorted({SCHEME[s] for s in srcs if q[s] in ("approx", "check")})
        r1 = all(bool(x) for x in pres); r2 = len(bad_schemes) <= 1
        if r1 and r2: C.append(nm)
        rows.append(dict(name=nm, presence={s: (x if isinstance(x, str) else bool(x)) for s, x in zip(srcs, pres)},
                         quality=q, approx_schemes=bad_schemes, rule1=r1, rule2=r2, in_C=r1 and r2,
                         share_v_gt0={s: round(V[s][nm] / N[s], 3) if N[s] else None for s in srcs},
                         n_v_gt0={s: V[s][nm] for s in srcs}, syn_share_v_gt0=round(sv[nm] / sn, 3), syn_n_v_gt0=sv[nm]))
    # keep master order; flip / skeleton inside C
    C = [n for n in S37 if n in C]
    flip = [C.index(pair_of(n)) if pair_of(n) else C.index(n) for n in C]
    edges = [("l_eye", "r_eye"), ("nose", "l_eye"), ("nose", "r_eye"), ("l_carpus", "l_front_hoof"), ("r_carpus", "r_front_hoof"),
             ("l_hock", "l_hind_hoof"), ("r_hock", "r_hind_hoof"), ("l_carpus", "r_carpus"), ("l_hock", "r_hock")]
    sk = [[C.index(a), C.index(b)] for a, b in edges if a in C and b in C]
    sig = SC.get("oks_sigma_prior", {})
    sig = sig.get("sigmas", sig) if isinstance(sig, dict) else {}
    C14 = [n for n in S37 if n in C or n in ("tail_base", "l_stifle", "r_stifle")]
    C15 = [n for n in S37 if n in C or n in ("l_stifle", "r_stifle", "l_elbow", "r_elbow")]
    CORE = [n for n in C if n in SC["sets"]["S15_annotation"]["names"]]   # points every K3 model predicts (S15 is the smallest set)
    out = {
        "_doc": "K3-H common keypoint set (scripts/k3/common_points.py). names in S37 master order; index_in_master = S37 index; "
                "flip_idx Ultralytics-style; skeleton = index pairs inside the set. C14/C15 = alternatives (not trained). "
                "core7 = C points that EVERY K3 model predicts (A-G and H), used for the cross-variant comparison.",
        "sets": {
            "C11_common": dict(names=C, n=len(C), flip_idx=flip, skeleton=sk, index_in_master=[S37.index(n) for n in C],
                               index_in_S22=[S22.index(n) if n in S22 else None for n in C]),
            "C14_no_horse30_mu": dict(names=C14, n=len(C14), index_in_master=[S37.index(n) for n in C14], trained=False),
            "C15_with_approx": dict(names=C15, n=len(C15), index_in_master=[S37.index(n) for n in C15], trained=False),
            "core7": dict(names=CORE, n=len(CORE), index_in_master=[S37.index(n) for n in CORE]),
        },
        "rule": __doc__.split("Rule for C")[1].split("Alternatives")[0].strip(),
        "instances": dict(N, synthetic_v11m2=sn),
        "mu2020_lr_check": "Mu 2020 left/right verified 2026-12-17 on all 10,000 frames: horse facing image-right (camera sees its right "
                           "side): right_eye visible 82 %, left_eye 16 %, rf_elbow 100 %, lf_elbow 1 %; facing left: the reverse.",
    }
    (ROOT / "configs/schema_common.json").write_text(json.dumps(out, indent=1))
    (ROOT / "research/k3_common_points.json").write_text(json.dumps(dict(rows=rows, mu2020_map=mumap), indent=1))
    # markdown
    hdr = "| point | " + " | ".join(srcs) + " | v11m2 syn | approx in | C |"
    L = ["# K3-H: common keypoint set C", "", f"Instances: " + ", ".join(f"{s} {N[s]:,}" for s in srcs) + f", NOCTALO v11m2 {sn:,}.",
         "Cell = share of instances with the point labelled (v > 0); `–` = source does not define it; `far*` = one-sided source "
         "(Horse-30 labels the near = right side only), far-side point masked.", "", hdr, "|---|" + "---|" * (len(srcs) + 3)]
    for r in rows:
        if not any(r["presence"].values()): continue
        cells = []
        for s in srcs:
            pr = r["presence"][s]
            cells.append("far*" if pr == "far-side masked" else "–" if not pr else f"{r['share_v_gt0'][s]:.2f}{'~' if r['quality'][s] in ('approx', 'check') else ''}")
        L.append(f"| {r['name']} | " + " | ".join(cells) + f" | {r['syn_share_v_gt0']:.2f} | {', '.join(r['approx_schemes']) or '–'} | {'**C**' if r['in_C'] else ''} |")
    L += ["", "`~` = mapping marked approx/check for that source.", "",
          f"**C ({len(C)})**: {', '.join(C)}", f"flip_idx: {flip}", "",
          f"C14 (alternative = the brief's C13; Horse-30 and Mu 2020 out, stifles approx in 3 schemes): {', '.join(C14)}",
          f"C15 (alternative, keeps approx stifle/elbow): {', '.join(C15)}",
          f"core7 (predicted by every K3 model incl. variant C = S15): {', '.join(CORE)}", "", "Rule:", "", out["rule"], "", out["mu2020_lr_check"]]
    (ROOT / "research/k3_common_points.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
