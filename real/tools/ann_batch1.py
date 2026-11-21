import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import ROOT
A = {}
def F(name, box, **k):
    A[name] = {"box": box, "kpts": {n: list(v) for n, v in k.items()}}
def E(name): A[name] = {"box": None, "kpts": {}}
F("night_stable1_001",[203,203,497,381],nose=(252,285,2),neck=(250,212,2),withers=(330,219,2),croup=(445,237,2),l_shoulder=(292,272,2),l_carpus=(287,322,2),l_front_hoof=(283,349,2),r_carpus=(303,297,2),r_front_hoof=(318,313,2),l_hock=(462,345,2),l_hind_hoof=(433,376,2))
F("night_stable1_012",[245,224,490,397],nose=(252,291,2),neck=(262,229,2),withers=(345,243,2),croup=(440,270,2),l_carpus=(285,310,2))
F("night_stable1_018",[210,243,495,395],nose=(213,289,2),neck=(263,251,2),withers=(320,250,2),croup=(445,263,2),l_carpus=(294,322,2),l_hind_hoof=(362,368,2))
F("night_stable1_025",[288,186,497,398],nose=(293,216,2),neck=(318,198,2),withers=(350,250,2),croup=(455,285,2),l_shoulder=(338,285,2),l_carpus=(318,308,2),l_front_hoof=(305,327,2),l_hind_hoof=(365,367,2))
F("night_stable1_031",[253,62,472,370],l_front_hoof=(298,212,2),l_hind_hoof=(354,366,2),withers=(335,150,2),croup=(427,200,2),tail_base=(438,260,2),tail_tip=(394,350,2))
F("night_stable1_038",[235,58,472,357],l_front_hoof=(310,248,2),l_hind_hoof=(365,337,2),r_front_hoof=(335,238,2),withers=(345,165,2),croup=(445,230,2),tail_base=(456,265,2),tail_tip=(412,352,2))
F("day_stable1_003",[233,60,418,226],nose=(257,128,2),neck=(250,74,2),l_ear=(236,92,2),withers=(290,68,2),croup=(385,100,2),tail_base=(405,115,2),tail_tip=(405,218,2),l_shoulder=(273,128,2),l_carpus=(306,150,2),l_front_hoof=(306,172,2),r_carpus=(279,150,2),r_front_hoof=(278,170,1),l_stifle=(362,152,2),l_hock=(388,180,2),l_hind_hoof=(372,222,2))
F("day_stable1_009",[238,58,396,224],nose=(255,133,2),neck=(252,62,2),withers=(291,69,2),croup=(376,99,2),tail_base=(384,108,2),tail_tip=(388,205,1),l_shoulder=(271,125,2),l_carpus=(303,149,2),l_front_hoof=(304,170,2),r_carpus=(262,140,2),r_front_hoof=(251,164,2),l_stifle=(356,158,2),l_hock=(382,181,2),l_hind_hoof=(366,221,2))
F("day_stable1_015",[212,88,320,233],neck=(228,58,2),withers=(255,77,2),croup=(288,103,2),tail_base=(297,116,2),tail_tip=(301,217,2),l_carpus=(250,140,2),l_front_hoof=(254,160,2),l_hock=(282,187,2),r_hock=(310,187,1),l_hind_hoof=(294,230,2),r_hind_hoof=(309,230,2))
F("day_stable1_020",[210,88,320,233],neck=(216,53,2),withers=(247,78,2),croup=(288,99,2),tail_base=(294,119,2),tail_tip=(303,219,2),l_carpus=(250,142,2),l_front_hoof=(255,163,2),l_hock=(282,186,2),r_hock=(310,186,1),l_hind_hoof=(295,228,2),r_hind_hoof=(309,228,2))
F("day_stable1_028",[215,88,322,232],neck=(238,52,2),withers=(250,78,2),croup=(288,102,2),tail_base=(300,125,2),tail_tip=(303,222,2),l_carpus=(251,149,2),l_front_hoof=(256,166,2),l_hock=(282,184,2),r_hock=(310,184,1),l_hind_hoof=(294,227,2),r_hind_hoof=(310,225,2))
F("day_stable1_034",[216,88,284,218],croup=(253,80,2),tail_base=(252,96,2),tail_tip=(253,178,2),l_hock=(247,160,2),r_hock=(275,160,2),l_hind_hoof=(247,212,2),r_hind_hoof=(284,194,2))
E("day_stable1_040")
F("day_wyze_001",[263,196,548,323],nose=(266,314,2),l_eye=(290,267,2),neck=(313,248,2),withers=(395,215,2),croup=(525,226,2),tail_base=(542,248,2),tail_tip=(537,305,2),l_hock=(526,287,2),l_hind_hoof=(510,317,2))
F("day_wyze_003",[342,148,512,260],nose=(363,170,2),neck=(383,185,2),withers=(410,195,2),croup=(495,205,2),l_front_hoof=(362,170,2),r_front_hoof=(398,168,1),l_hind_hoof=(480,173,2),r_hind_hoof=(498,165,2))
F("day_wyze_010",[281,172,514,264],nose=(285,235,2),neck=(322,232,2),withers=(365,250,2),croup=(494,236,2),tail_base=(511,240,2),l_front_hoof=(390,172,2),l_carpus=(358,178,1),l_hind_hoof=(472,188,2),l_hock=(450,190,1))
F("day_wyze_018",[283,174,500,298],nose=(293,274,2),neck=(335,268,2),withers=(372,258,2),croup=(474,237,2),tail_base=(496,235,2),l_front_hoof=(292,228,2),r_front_hoof=(350,212,2),l_hind_hoof=(447,178,2),r_hind_hoof=(412,178,2))
F("day_wyze_026",[272,182,490,325],nose=(327,314,2),r_eye=(366,290,2),neck=(372,281,2),withers=(390,272,2),croup=(466,252,2),tail_base=(482,240,2),l_front_hoof=(278,226,2),r_front_hoof=(338,212,2),l_hind_hoof=(440,182,2),r_hind_hoof=(415,178,2))
F("day_wyze_036",[326,187,494,277],nose=(329,238,2),neck=(361,222,2),withers=(383,260,2),croup=(478,243,2),tail_base=(490,233,2),l_front_hoof=(343,192,2),l_hind_hoof=(440,190,2),r_hind_hoof=(420,185,2))
F("day_wyze_047",[350,188,628,342],withers=(405,205,2),croup=(560,215,2),tail_base=(595,213,2),tail_tip=(620,198,1))
os.makedirs(os.path.join(ROOT,"annot"), exist_ok=True)
for n, a in A.items(): json.dump(a, open(os.path.join(ROOT,"annot",n+".json"),"w"), indent=0)
print(len(A))
