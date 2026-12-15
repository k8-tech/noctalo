"""Leg QA statistics of a set of per-frame records (old v11m audit dry runs, or a v11m2 dataset meta). Writes JSON + prints a summary.
python research/legs_fix/audit_stats.py audit out/v11m_legaudit research/legs_fix/stats_v11m.json
python research/legs_fix/audit_stats.py meta datasets/noctalo22_v11m2/meta.json research/legs_fix/stats_v11m2.json"""
import sys, json, glob, collections, numpy as np
sys.path.insert(0, "src"); import legqa
mode, src, out = sys.argv[1:4]
rows = []
if mode == "audit":
    rep = json.load(open("research/legs_fix/audit_repro.json"))
    for f in sorted(glob.glob(f"{src}/chunk_*/dry_seq_*.json")):
        d = json.load(open(f)); sid = f"seq_{d['series']:03d}"
        for fr in d["frames"]: rows.append(dict(series=sid, exact=rep.get(sid, 99) < 0.5, ratio=fr["ratio"], ang=fr["ang"], hoof_gap=fr["hoof_gap"], cannon_gap=fr["cannon_gap"], activity=fr["activity"]))
else:
    for e in json.load(open(src)):
        q = e["legqa"]; rows.append(dict(series=e["series"], exact=True, ratio=None, max_stretch=q["max_stretch"], worst=q["worst_bone"], ang=q["ang"], hoof_gap=q["hoof_gap"], cannon_gap=q["cannon_gap"], activity=e["activity"]))
rows = [r for r in rows if r["exact"]]
def ms(r): return r["max_stretch"] if r["ratio"] is None else max(abs(v - 1) for v in r["ratio"].values())
st = np.array([ms(r) for r in rows])
bad = [legqa.check(dict(ratio=r["ratio"] or {"x": 1 + r["max_stretch"]}, ang=r["ang"], hoof_gap=r["hoof_gap"], cannon_gap=r["cannon_gap"])) for r in rows]
kinds = collections.Counter(k.split(":")[0] for b in bad for k in set(x.split(":")[0] for x in b))
seg = collections.Counter()
if rows[0]["ratio"] is not None:
    for r in rows:
        w = max(r["ratio"], key=lambda k: abs(r["ratio"][k] - 1))
        if abs(r["ratio"][w] - 1) > 0.01: seg[w.replace(".001", "").replace("DEF-", "")] += 1
act = collections.defaultdict(list)
for r, s in zip(rows, st): act[r["activity"]].append(s)
S = dict(frames=len(rows), series=len({r["series"] for r in rows}), stretch_gt1pct=int((st > 0.01).sum()), share_stretch_gt1pct=round(float((st > 0.01).mean()), 4),
         stretch_gt5pct=int((st > 0.05).sum()), stretch_gt10pct=int((st > 0.10).sum()), max_stretch_median=round(float(np.median(st)), 4),
         max_stretch_p90=round(float(np.quantile(st, 0.9)), 4), max_stretch_max=round(float(st.max()), 4), frames_any_rule_broken=sum(1 for b in bad if b),
         rule_counts=dict(kinds), worst_bone_when_stretched=dict(seg.most_common()),
         angle_min={j: round(min(r["ang"][j] for r in rows), 1) for j in rows[0]["ang"]}, angle_max={j: round(max(r["ang"][j] for r in rows), 1) for j in rows[0]["ang"]},
         stretch_gt1pct_by_activity={a: f"{sum(1 for v in vs if v > 0.01)}/{len(vs)}" for a, vs in sorted(act.items())})
json.dump(S, open(out, "w"), indent=1); print(json.dumps(S, indent=1))
