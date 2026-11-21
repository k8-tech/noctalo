"""Compare my labels (annot_v2 for night, annot for day = v1) with the blind second look. Distance per point as fraction of body length (neck->croup of mine)."""
import json, glob, os, math, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import NAMES, ROOT
rows = {}; per = {n: [] for n in NAMES}; swaps = []; frames = []
for f in sorted(glob.glob(ROOT + "/v2/second_look/*.json")):
    n = os.path.basename(f)[:-5]
    mine_p = f"{ROOT}/{'annot_v2' if n.startswith('night') else 'annot'}/{n}.json"
    a = json.load(open(mine_p))["kpts"]; b = json.load(open(f))["kpts"]
    if "neck" in a and "croup" in a: L = math.dist(a["neck"][:2], a["croup"][:2])
    elif "withers" in a and "croup" in a: L = math.dist(a["withers"][:2], a["croup"][:2]) * 1.8
    else: L = None
    frames.append(n)
    if not L: continue
    # left/right swap test: would exchanging the second look's L/R match mine better?
    sw_gain = 0; c = 0
    for l, r in (("l_shoulder","r_shoulder"),("l_carpus","r_carpus"),("l_front_hoof","r_front_hoof"),("l_stifle","r_stifle"),("l_hock","r_hock"),("l_hind_hoof","r_hind_hoof")):
        if all(k in a and a[k][2] > 0 for k in (l, r)) and all(k in b and b[k][2] > 0 for k in (l, r)):
            d_same = math.dist(a[l][:2], b[l][:2]) + math.dist(a[r][:2], b[r][:2]); d_sw = math.dist(a[l][:2], b[r][:2]) + math.dist(a[r][:2], b[l][:2])
            c += 1; sw_gain += d_sw < d_same
    if c >= 2 and sw_gain >= c - 0: swaps.append((n, sw_gain, c))
    for k in NAMES:
        if k in a and k in b and a[k][2] > 0 and b[k][2] > 0:
            per[k].append((n, math.dist(a[k][:2], b[k][:2]) / L))
print("кадров сравнено:", len(frames))
print("| точка | пар | среднее расхождение (доля длины корпуса) | доля пар >10% | ненадёжна (>10%) |\n|---|---|---|---|---|")
for k in NAMES:
    v = [d for _, d in per[k]]
    if not v: print(f"| {k} | 0 | — | — | нет данных |"); continue
    m = sum(v)/len(v); share = sum(d > 0.10 for d in v)/len(v)
    print(f"| {k} | {len(v)} | {m*100:.1f}% | {share*100:.0f}% | {'ДА' if m > 0.10 else 'нет'} |")
print("\nвозможная путаница лево/право (все пары лучше совпали при обмене):", swaps)
w = sorted([(n, sum(d for k in NAMES for nn, d in per[k] if nn == n) / max(1, sum(1 for k in NAMES for nn, d in per[k] if nn == n))) for n in frames], key=lambda t: -t[1])
print("\nкадры по среднему расхождению:", [(n, f"{d*100:.0f}%") for n, d in w])
