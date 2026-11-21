"""python check_v2.py <annot_dir> -> per-frame table of automatic checks (night_stable1 only; poses from v2/cards_night.json)"""
import json, glob, os, sys, math
sys.path.insert(0, os.path.dirname(__file__))
from lib import NAMES, ZONES, inzone, ROOT
A = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "annot_v2")
I = {n: i for i, n in enumerate(NAMES)}
cards = {c["frame"]: c for c in json.load(open(ROOT + "/v2/cards_night.json"))}
# segment length / body length (withers-croup) thresholds
# body length L = neck(poll) -> croup (more stable than withers-croup, which collapses in rear view)
LIM = {("l_shoulder","l_carpus"):(0.02,0.45),("r_shoulder","r_carpus"):(0.02,0.45),("l_carpus","l_front_hoof"):(0.02,0.35),("r_carpus","r_front_hoof"):(0.02,0.35),
       ("l_stifle","l_hock"):(0.02,0.45),("r_stifle","r_hock"):(0.02,0.45),("l_hock","l_hind_hoof"):(0.02,0.45),("r_hock","r_hind_hoof"):(0.02,0.45),
       ("neck","withers"):(0.05,0.75),("tail_base","tail_tip"):(0.05,0.90),("nose","neck"):(0.05,0.60),("withers","croup"):(0.2,1.0)}
FR = sorted(glob.glob(A + "/night_stable1_*.json"))
data = {os.path.basename(f)[:-5]: json.load(open(f)) for f in FR}
def pts(a): return {k: v for k, v in a["kpts"].items() if v[2] > 0}
rows = []; prev = None
for n, a in data.items():
    p = pts(a); issues = []
    k = a["kpts"]
    if not k: rows.append((n, 0, "EMPTY")); continue
    b = a["box"]
    for name, (x, y, v) in p.items():
        if v == 2 and not (b[0] <= x <= b[2] and b[1] <= y <= b[3]): issues.append(f"v2 вне бокса:{name}")
    if "neck" in p and "withers" in p and "croup" in p:
        L = math.dist(p["neck"][:2], p["croup"][:2])
        for (s, t), (lo, hi) in LIM.items():
            if s in p and t in p:
                r = math.dist(p[s][:2], p[t][:2]) / L
                if not lo <= r <= hi: issues.append(f"сегмент {s}-{t}={r:.2f}L")
        # left/right: sign of cross((croup->withers), (pt - croup)); L and R must be opposite and L must be the camera-facing side given card
        # left/right: the camera-facing side is the left one (card: "левый бок"), so for every L/R pair that is present the left point must lie
        # farther from the body axis (neck->croup) than the right one
        ax, ay = p["croup"][0]-p["neck"][0], p["croup"][1]-p["neck"][1]; an = math.hypot(ax, ay)
        dist = lambda q: abs(ax*(p[q][1]-p["neck"][1]) - ay*(p[q][0]-p["neck"][0])) / an
        for l, r in (("l_shoulder","r_shoulder"),("l_carpus","r_carpus"),("l_front_hoof","r_front_hoof"),("l_stifle","r_stifle"),("l_hock","r_hock"),("l_hind_hoof","r_hind_hoof")):
            if l in p and r in p and dist(l) < dist(r) - 2: issues.append(f"лево/право: {l} ближе к оси, чем {r}")
        # lone leg points
        for chain in (("l_shoulder","l_carpus","l_front_hoof"),("r_shoulder","r_carpus","r_front_hoof"),("l_stifle","l_hock","l_hind_hoof"),("r_stifle","r_hock","r_hind_hoof")):
            present = [c for c in chain if c in p]
            if len(present) == 1 and present[0] != chain[0]: issues.append(f"одиночная точка ноги:{present[0]}")
        # temporal
        if prev and prev[0] == n.rsplit("_",1)[0] and "neck" in prev[2] and "croup" in prev[2]:
            pf = prev[1]; pose_same = cards[n]["pose"] == cards[prev[3]]["pose"]
            if pose_same:
                Lp = math.dist(prev[2]["neck"][:2], prev[2]["croup"][:2]); worst = ("", 0)
                for name in p:
                    if name in prev[2]:
                        d = math.dist(p[name][:2], prev[2][name][:2]) / Lp
                        if d > worst[1]: worst = (name, d)
                if worst[1] > 0.15: issues.append(f"прыжок {worst[0]} {worst[1]*100:.0f}% от пред. кадра")
        prev = (n.rsplit("_",1)[0], None, p, n)
    else:
        issues.append("нет холки/крупа"); prev = None
    nv2 = sum(1 for v in p.values() if v[2] == 2); nv1 = sum(1 for v in p.values() if v[2] == 1)
    if len(p) < 10: issues.append(f"размечено {len(p)} (<10)")
    rows.append((n, len(p), "; ".join(issues) or "ok", nv2, nv1))
print("| кадр | точек | v=2 | v=1 | проверки |\n|---|---|---|---|---|")
for r in rows: print(f"| {r[0]} | {r[1]} | {r[3] if len(r)>3 else 0} | {r[4] if len(r)>4 else 0} | {r[2]} |")
bad = [r for r in rows if r[2] != "ok"]; print(f"\nкадров с замечаниями: {len(bad)} из {len(rows)}")
