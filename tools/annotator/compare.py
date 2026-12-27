"""What did the reviewer change? python tools/annotator/compare.py [batch ...] -> per-point table over frames marked done.
Error is in percent of the horse's size (diagonal of the box around the checked points)."""
import json, math, sys
from pathlib import Path
BASE = Path(__file__).resolve().parents[2] / "real/anno26"
NAMES = json.loads((Path(__file__).parent / "src/points.json").read_text())
batches = sys.argv[1:] or sorted(p.name for p in BASE.iterdir() if p.is_dir())
S = [dict(n=0, moved=0, err=[], dx=[], dy=[], vis=0, added=0, removed=0) for _ in range(26)]; frames = 0
for b in batches:
    for f in sorted((BASE / b / "checked").glob("*.json")):
        c = json.loads(f.read_text()); d = json.loads((BASE / b / "draft" / f.name).read_text())
        if not c.get("done") or c.get("skip"): continue
        frames += 1
        pl = [p for p in c["points"] if p[2]]
        size = math.hypot(max(p[0] for p in pl) - min(p[0] for p in pl), max(p[1] for p in pl) - min(p[1] for p in pl)) or 1
        for i, (a, z) in enumerate(zip(d["points"], c["points"])):
            s = S[i]
            if not a[2] and z[2]: s["added"] += 1
            elif a[2] and not z[2]: s["removed"] += 1
            elif a[2] and z[2]:
                e = math.hypot(z[0] - a[0], z[1] - a[1]); s["n"] += 1; s["err"].append(100 * e / size)
                s["dx"].append(100 * (z[0] - a[0]) / size); s["dy"].append(100 * (z[1] - a[1]) / size)
                s["moved"] += e > 0.5; s["vis"] += a[2] != z[2]
print(f"frames done: {frames}")
print(f"{'#':>2} {'point':28} {'n':>3} {'moved':>5} {'err%':>5} {'dx%':>5} {'dy%':>5} {'vis':>3} {'add':>3} {'del':>3}")
m = lambda a: sum(a) / len(a) if a else 0
for i, s in enumerate(S):
    print(f"{i:>2} {NAMES[i]['name']:28} {s['n']:>3} {s['moved']:>5} {m(s['err']):>5.1f} {m(s['dx']):>5.1f} {m(s['dy']):>5.1f} {s['vis']:>3} {s['added']:>3} {s['removed']:>3}")
