"""Balanced plan for dataset v1: python make_plan.py <out_dir> [n=1000] [seed=1]. Writes plan_01.json ... (chunks of 100) and plan_all.json.
Every stall template n/25 times, every base pose >= 15, every coat >= 10, light presets by category share x weight (all >= 10), mount/lens/aspect balanced."""
import sys, os, json, random
sys.argv += [] ; out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["NOCTA_NO_BPY"] = "1"
from poses2 import base_poses as bp, sampler as p2s
import importlib.util
rng = random.Random(seed)
def quota(weights, total, minimum=0):
    k = list(weights); q = {a: minimum for a in k}; rest = total - minimum * len(k); tw = sum(weights.values())
    raw = {a: rest * weights[a] / tw for a in k}
    for a in k: q[a] += int(raw[a])
    for a in sorted(k, key=lambda a: raw[a] - int(raw[a]), reverse=True)[: total - sum(q.values())]: q[a] += 1
    return q
def expand(q): l = [a for a, c in q.items() for _ in range(c)]; rng.shuffle(l); return l
# stalls
stalls = [i % 25 + 1 for i in range(n)]; rng.shuffle(stalls)
# light (parse lighting.py tables without importing bpy)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lighting.py")).read()
import re, ast
SH = ast.literal_eval(re.search(r"^SHARES = (\{.*?\})", src, re.M).group(1)); WT = ast.literal_eval(re.search(r"^WEIGHTS = (\{.*?\n\})", src, re.M | re.S).group(1))
cat = {}
for m in re.finditer(r'@preset\("(\w+)", "(\w+)"', src): cat[m.group(1)] = m.group(2)
pw = {}
for c in SH:
    names = [x for x in cat if cat[x] == c]; tw = sum(WT[x] for x in names)
    for x in names: pw[x] = SH[c] * WT[x] / tw
lights = expand(quota(pw, n, 10))
# coats
csrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "coats.py")).read()
m_ = re.search(r"coat_shares=dict\((.*?)\)", csrc, re.S); CS = eval("dict(" + m_.group(1) + ")")
coats = expand(quota(CS, n, 10))
# poses: min 15 per base, the rest to bring group shares towards DIST
DIST = p2s.DIST; groups = {g: p2s.GROUP_POSES[g] for g in DIST}; q = {b: 15 for g in groups.values() for b in g}; rest = n - sum(q.values())
gc = {g: 15 * len(b) for g, b in groups.items()}
for _ in range(rest):                                       # give each extra frame to the group furthest below its target share, then to its least used base
    g = max(DIST, key=lambda g: DIST[g] * n - gc[g]); b = min(groups[g], key=lambda b: q[b]); q[b] += 1; gc[g] += 1
bases = expand(q)
mounts = [["center", "corner", "wall"][i % 3] for i in range(n)]; rng.shuffle(mounts)
lenses = [["fisheye", "wide"][i % 2] for i in range(n)]; rng.shuffle(lenses)
aspects = [["4:3", "16:9"][i % 2] for i in range(n)]; rng.shuffle(aspects)
plan = [dict(stall=stalls[i], light=lights[i], coat=coats[i], base=bases[i], mount=mounts[i], lens=lenses[i], aspect=aspects[i]) for i in range(n)]
os.makedirs(out, exist_ok=True); json.dump(plan, open(f"{out}/plan_all.json", "w"), indent=0)
for c in range(n // 100): json.dump(plan[c * 100:(c + 1) * 100], open(f"{out}/plan_{c + 1:02d}.json", "w"))
from collections import Counter
print("groups", Counter(p2s.bp.POSES[b['base']][1].group for b in plan)); print("min coat", min(Counter(coats).values()), "min light", min(Counter(lights).values()), "min base", min(Counter(bases).values()), "stall", set(Counter(stalls).values()))
