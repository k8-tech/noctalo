"""Visibility check report: python check_vis.py <dataset_dir> [min_share]
Reads meta_*.json written by gen.py with CHECK_VIS=1 and the label files, and compares, for every point with v=1 or v=2,
the flag in the txt with the marker pass. A marker "is in the frame" if at least 4 px of it are seen in the marker render
(4x the frame size) and at least min_share (default 5%) of what it shows with nothing in the way.
Prints one row per point: agree, false "visible" (txt says 2, marker hidden), false "occluded" (txt says 1, marker seen)."""
import sys, json, glob, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus",
       "r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
d = sys.argv[1]; share = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else 0.05
MIN_PX = 4                      # in the marker render, which is 4x the frame size (2560x1920)
meta = [f for p in sorted(glob.glob(f"{d}/meta_*.json")) for f in json.load(open(p)) if "vis_check" in f and ("--crop" not in sys.argv or f.get("crop"))]
by_kind = {}                    # --crop: only the partial-view frames (task 6), with a table per kind of cut
rows = {k: [0, 0, 0, 0] for k in KPT}; cases = []       # agree, false visible, false occluded, skipped
for f in meta:
    txt = open(f"{d}/labels/train/{f['image']}.txt").read().split(); vs = [int(float(txt[5 + 3 * j + 2])) for j in range(22)]
    for j, k in enumerate(KPT):
        v, seen, alone = f["vis_check"][k][:3]
        assert v == vs[j], (f["image"], k, v, vs[j])       # the meta copy must be what is in the txt
        if v == 0 or alone < MIN_PX: rows[k][3] += 1; continue     # outside the frame, or marker outside the zone / frame
        marker = seen >= MIN_PX and seen >= share * alone
        bk = by_kind.setdefault((f.get("crop") or {}).get("kind", "-"), [0, 0, 0]); bk[0 if (v == 2) == marker else 1 if v == 2 else 2] += 1
        if (v == 2) == marker: rows[k][0] += 1
        else:
            rows[k][1 if v == 2 else 2] += 1; cases.append((f["image"], f["pose"], k, v, seen, alone, f["vis_check"][k][3:]))
print(f"{len(meta)} frames, marker counts as seen at >= {MIN_PX} px (4x render) and >= {share:.0%} of its unoccluded area")
print(f"{'point':<14}{'compared':>9}{'agree':>7}{'false visible':>15}{'false occluded':>16}{'agree %':>9}{'skipped':>9}")
T = [0, 0, 0, 0]
for k in KPT:
    a, fv, fo, sk = rows[k]; n = a + fv + fo; T = [T[i] + rows[k][i] for i in range(4)]
    print(f"{k:<14}{n:>9}{a:>7}{fv:>15}{fo:>16}{(100 * a / n if n else 0):>8.1f}%{sk:>9}")
n = T[0] + T[1] + T[2]; print(f"{'ALL':<14}{n:>9}{T[0]:>7}{T[1]:>15}{T[2]:>16}{100 * T[0] / n:>8.1f}%{T[3]:>9}")
if "--crop" in sys.argv:
    print(f"\n{'kind of cut':<14}{'compared':>9}{'agree':>7}{'false visible':>15}{'false occluded':>16}{'agree %':>9}")
    for kd, (a, fv, fo) in by_kind.items(): print(f"{kd:<14}{a + fv + fo:>9}{a:>7}{fv:>15}{fo:>16}{100 * a / max(1, a + fv + fo):>8.1f}%")
if "-v" in sys.argv:
    for c in cases: print("  ", *c)
