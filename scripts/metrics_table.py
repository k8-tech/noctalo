"""Side-by-side metrics of two eval_v10s.py results: python scripts/metrics_table.py <base eval.json> <new eval.json>  (Markdown on stdout)."""
import sys, json
A, B = (json.load(open(p)) for p in sys.argv[1:3])
def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d
def f(x): return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
print("# Metrics: pose_v1 (old) vs pose_v10s (new)\n")
print(f"old: `{A.get('weights')}`  \nnew: `{B.get('weights')}`\n")
print("found = best box IoU >= 0.3 at conf 0.25; PCK@0.1 / @0.2 of the GT box diagonal (all points with v > 0, missed horses count as misses).\n")
rows = [("Synthetic held-out series", "syn_series_val", "per_series"), ("Test100, standing only", "syn_test100", "standing_only"),
        ("Real CCTV", "real", "custom")]
print("| set | group | model | box mAP50 | pose mAP50 | pose mAP50-95 | found | PCK@0.1 | PCK@0.2 | head | body | front legs | hind legs |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for title, key, sub in rows:
    grp_keys = sorted(set((g(A, key, sub) or {}).keys()) | set((g(B, key, sub) or {}).keys()), key=lambda k: (k != "ALL", k))
    for gk in grp_keys:
        for name, R in (("old", A), ("new", B)):
            c = g(R, key, sub, gk) or {}; u = g(R, key, "ultralytics") if gk == "ALL" else None
            p = c.get("pck10", {})
            print(f"| {title} | {gk} | {name} | {f(g(u, 'box_map50'))} | {f(g(u, 'pose_map50'))} | {f(g(u, 'pose_map50_95'))} | "
                  f"{c.get('found', 'n/a')}/{c.get('images', 'n/a')} | {f(c.get('pck10_all'))} | {f(c.get('pck20_all'))} | "
                  f"{f(p.get('head'))} | {f(p.get('body'))} | {f(p.get('front_legs'))} | {f(p.get('hind_legs'))} |")
print("\n## Jitter on the held-out series (px between neighbouring frames, lower is better)\n")
print("| series | old mean / p90 | new mean / p90 | true step |")
print("|---|---|---|---|")
for sid in sorted((g(B, "syn_series_val", "jitter") or {}).keys()):
    a = g(A, "syn_series_val", "jitter", sid) or {}; b = g(B, "syn_series_val", "jitter", sid) or {}
    print(f"| {sid} | {f(a.get('jitter_px_mean'))} / {f(a.get('jitter_px_p90'))} | {f(b.get('jitter_px_mean'))} / {f(b.get('jitter_px_p90'))} | {f(b.get('true_step_px_mean'))} |")
print("\n## Held-out series by behaviour and day / night (new model)\n")
for sub in ("per_behaviour", "day_night"):
    for k, c in sorted((g(B, "syn_series_val", sub) or {}).items()):
        print(f"- {sub} {k}: found {c['found']}/{c['images']}, PCK@0.1 {f(c['pck10_all'])}, PCK@0.2 {f(c['pck20_all'])}")
print("\n## Worst points, real frames (mean px, new model)\n")
for k, c in sorted((g(B, "real", "custom") or {}).items()):
    print(f"- {k}: {c.get('worst_kpt_px')}")
