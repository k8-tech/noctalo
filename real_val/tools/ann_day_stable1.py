"""day_stable1 remaining frames: propagate the v1 keyframes (003, 009, 015, 020, 028, 034) by the shift of the background-subtraction box;
035 labelled by hand; 036-044 empty (horse has left through the back-left door / fewer than 3 v=2 points)."""
import json, os, sys, shutil
sys.path.insert(0, os.path.dirname(__file__))
from lib import ROOT
OUT = ROOT + "/annot_v3_day"; os.makedirs(OUT, exist_ok=True)
B = json.load(open(ROOT + "/v2/day_stable1_boxes.json"))
def box(n): return B[f"day_stable1_{n:03d}"]
SEG = {3: range(1, 9), 9: range(9, 12), 15: range(12, 19), 20: range(19, 24), 28: range(24, 31), 34: range(31, 35)}
for key, rng in SEG.items():
    kf = json.load(open(f"{ROOT}/annot/day_stable1_{key:03d}.json")); kb = box(key)
    for n in rng:
        nm = f"day_stable1_{n:03d}"
        if n == key: json.dump(kf, open(f"{OUT}/{nm}.json", "w")); continue
        b = box(n)
        dx = max(-25, min(25, ((b[0]+b[2])-(kb[0]+kb[2]))/2)); dy = max(-20, min(20, ((b[1]+b[3])-(kb[1]+kb[3]))/2))
        k = {a: ([round(v[0]+dx), round(v[1]+dy), v[2]] if v[2] else v) for a, v in kf["kpts"].items()}
        bb = kf["box"]; json.dump({"box": [round(bb[0]+dx), round(bb[1]+dy), round(bb[2]+dx), round(bb[3]+dy)], "kpts": k, "propagated_from": key, "shift": [dx, dy]}, open(f"{OUT}/{nm}.json", "w"))
json.dump({"box": [215,88,275,190], "kpts": {"tail_base": [242,72,1], "tail_tip": [240,182,2], "r_hock": [255,130,2], "r_hind_hoof": [258,160,2], "r_stifle": [262,100,1]}}, open(f"{OUT}/day_stable1_035.json", "w"))
for n in range(36, 45): json.dump({"box": None, "kpts": {}}, open(f"{OUT}/day_stable1_{n:03d}.json", "w"))
print(len(os.listdir(OUT)))
