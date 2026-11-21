"""Night video, v2 labelling by pose card. Frame coords. Segments: A 001-011 standing; B 012 lowering; C 013-020 sternal."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import ROOT
OUT = os.path.join(ROOT, "annot_v2"); os.makedirs(OUT, exist_ok=True)
def save(n, box, k): json.dump({"box": box, "kpts": {a: list(b) for a, b in k.items()}}, open(f"{OUT}/night_stable1_{n:03d}.json", "w"))
A = dict(nose=(244,285,2), neck=(256,208,2), withers=(315,231,2), croup=(430,245,2), tail_base=(494,292,2),
  l_shoulder=(285,282,2), l_carpus=(293,322,2), l_front_hoof=(285,347,2),
  r_shoulder=(290,222,1), r_carpus=(305,298,2), r_front_hoof=(316,318,2),
  l_stifle=(425,322,1), l_hock=(468,338,2), l_hind_hoof=(432,375,2),
  r_stifle=(440,262,1), r_hock=(460,300,1))
for n in range(1, 12): save(n, [211,203,497,380], A)
B = dict(nose=(246,291,2), neck=(259,229,2), withers=(318,252,2), croup=(432,285,2), tail_base=(476,338,2), tail_tip=(458,397,2),
  l_shoulder=(288,288,2), l_carpus=(278,306,2), l_front_hoof=(291,350,2),
  r_shoulder=(300,255,1),
  l_stifle=(372,318,2), l_hock=(406,378,2), l_hind_hoof=(353,363,2),
  r_stifle=(435,300,1), r_hock=(455,340,1))
save(12, [232,225,488,402], B)
C = dict(nose=(213,294,2), neck=(268,254,2), withers=(320,262,2), croup=(432,278,2), tail_base=(478,318,2), tail_tip=(447,398,2),
  l_shoulder=(303,297,2), l_carpus=(297,325,2), l_front_hoof=(330,338,2),
  r_shoulder=(312,268,1),
  l_stifle=(383,320,2), l_hock=(404,375,2), l_hind_hoof=(362,369,2),
  r_stifle=(435,300,1), r_hock=(455,335,1))
for n in range(13, 21):
    k = dict(C)
    if n >= 19: k["nose"] = (212,288,2)
    save(n, [211,243,490,410], k)
print("ok")

# ---- part 2: frames 021-042 ----
def lerp(a, b, t):
    out = {}
    for k in a:
        if k in b: out[k] = (round(a[k][0]+(b[k][0]-a[k][0])*t), round(a[k][1]+(b[k][1]-a[k][1])*t), min(a[k][2], b[k][2]))
    return out
L21 = dict(C); L21.update(nose=(222,282,2), neck=(272,250,2), withers=(333,262,2))
L25 = dict(nose=(294,225,2), neck=(318,192,2), withers=(365,255,2), croup=(443,288,2), tail_base=(478,335,2), tail_tip=(445,413,2),
  l_shoulder=(330,288,2), l_carpus=(322,322,2), l_front_hoof=(300,330,2), r_shoulder=(345,262,1),
  l_stifle=(392,325,2), l_hock=(408,372,2), l_hind_hoof=(362,368,2), r_stifle=(440,310,1), r_hock=(458,345,1))
for n in range(21, 26): save(n, [215,185,492,420], lerp(L21, L25, (n-21)/4))
for n in (26, 27, 28):
    k = dict(L25); k["nose"] = (294-3*(n-25), 225+2*(n-25)*0, 2); k["neck"] = (318-4*(n-25), 192, 2)
    save(n, [215,185,492,420], k)
D29 = dict(nose=(303,214,2), neck=(330,188,2), withers=(372,246,2), croup=(436,278,2), tail_base=(480,350,2),
  l_shoulder=(338,272,2), l_carpus=(316,300,2), l_front_hoof=(312,326,2), r_shoulder=(360,262,1),
  l_stifle=(425,322,1), l_hock=(398,362,2), l_hind_hoof=(366,372,2), r_stifle=(470,310,1), r_hock=(485,355,1))
save(29, [290,175,495,395], D29)
D30 = dict(D29); D30.update(nose=(300,150,2), neck=(318,128,2), withers=(362,185,2), croup=(440,250,2), tail_base=(478,320,2),
  l_shoulder=(335,235,2), l_carpus=(318,260,2), l_front_hoof=(312,290,2), l_hind_hoof=(365,350,2), l_hock=(398,340,2), l_stifle=(425,290,1))
save(30, [285,110,495,380], D30)
T = dict(nose=(232,86,2), neck=(272,66,2), withers=(372,160,2), croup=(440,236,2), tail_base=(456,286,2), tail_tip=(430,358,2),
  l_shoulder=(335,172,2), l_carpus=(312,214,2), l_front_hoof=(310,243,2),
  r_shoulder=(385,170,1), r_carpus=(338,205,1), r_front_hoof=(336,224,2),
  l_stifle=(405,255,1), l_hock=(388,305,2), l_hind_hoof=(362,330,2),
  r_stifle=(470,240,1), r_hock=(480,290,1))
for n in range(31, 43): save(n, [225,48,495,362], T)
print("part2 ok")

# ---- part 3: corrections after overlay review ----
def edit(n, **kv):
    p = f"{OUT}/night_stable1_{n:03d}.json"; a = json.load(open(p))
    for k, v in kv.items():
        if v is None: a["kpts"].pop(k, None)
        else: a["kpts"][k] = list(v)
    json.dump(a, open(p, "w"))
noses = {22:((256,232),(284,215)), 23:((286,222),(298,204)), 24:((286,214),(307,206)), 25:((296,222),(318,192)), 26:((290,224),(314,192)), 27:((289,222),(310,192)), 28:((285,222),(306,190))}
for n, (no, ne) in noses.items(): edit(n, nose=(*no,2), neck=(*ne,2))
# standing rear view: spine inside the silhouette, no nose, right hind chain only stifle
dx = {31:15, 32:8, 33:5, 34:-2}
for n in range(31, 43):
    o = dx.get(n, 0)
    edit(n, nose=None, withers=(355+o,172,2), croup=(428+o,222,2), tail_base=(430+o,262,2), tail_tip=(414+o,343,2),
         l_shoulder=(330+o,180,2), r_shoulder=(370+o,186,1), r_stifle=(440+o,262,1), r_hock=None,
         l_stifle=(405+o,255,1), l_hock=(388+o,305,2), l_hind_hoof=(362+o,330,2), neck=(272+o//2,66,2))
edit(29, nose=(311,216,2), r_hock=None, r_stifle=(455,300,1))
edit(30, nose=(308,152,2), r_hock=None, r_stifle=(455,285,1))
print("part3 ok")

# ---- part 4: fixes after the blind second look (visual check of mine vs blind on 003, 014, 026, 032) ----
for n in range(13, 29):                       # lying frames: tail starts lower on the rump and the dark tail goes further down
    edit(n, tail_base=(481, 338 if n < 21 else 345, 2), tail_tip=(453, 424, 2))
    p = f"{OUT}/night_stable1_{n:03d}.json"; a = json.load(open(p)); b = a["box"]; b[3] = max(b[3], 430); json.dump(a, open(p, "w"))
for n in range(23, 29):                       # nose was left of the muzzle on the head-up frames
    p = f"{OUT}/night_stable1_{n:03d}.json"; a = json.load(open(p)); x, y, v = a["kpts"]["nose"]; a["kpts"]["nose"] = [x + 9, y - 3, v]; json.dump(a, open(p, "w"))
edit(32, l_carpus=(311,199,2), l_front_hoof=(300,214,2))   # front leg is raised in 032; hoof is the dark round blob at (300,213)
print("part4 ok")
