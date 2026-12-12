"""Кинематическая модель лошади: углы суставов -> 3D, посадка на пол, баланс, проверки правдоподобия.

Система координат: x вперёд (вдоль корпуса), y влево, z вверх, метры. Лошадь ~1.6 м в холке.
Все углы в градусах, 0 = нейтральная стойка «стоит прямо». Знаки заданы в LIMITS (колонка dir).
Тело = капсулы (отрезок + радиус); пересечения, пол и опора считаются по ним.
"""
import math
import numpy as np

D = math.pi / 180.0


def Rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def Rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ───────────────────────── ограничения суставов (редактируемая таблица) ─────────────────────────
# (сустав, ключ, направление «+», min, max, σ шума)   — всё в градусах, относительно нейтральной стойки
LIMITS_TABLE = [
    ("шея, нижняя половина", "n1_p", "+ = шея вверх", -95, 30, 7),
    ("шея, нижняя половина", "n1_y", "+ = изгиб влево", -55, 55, 7),
    ("шея, верхняя половина", "n2_p", "+ = затылок вверх", -40, 45, 6),
    ("шея, верхняя половина", "n2_y", "+ = изгиб влево", -50, 50, 6),
    ("голова", "h_p", "+ = нос вверх", -50, 40, 6),
    ("голова", "h_y", "+ = поворот влево", -40, 40, 6),
    ("голова", "h_r", "+ = левое ухо вверх", -30, 30, 5),
    ("плечо (перед)", "sh_p", "+ = нога вперёд", -45, 85, 5),
    ("плечо (перед)", "sh_a", "+ = нога в сторону от корпуса", -15, 40, 4),
    ("локоть", "el", "+ = сгибание (предплечье вперёд-вверх)", -30, 100, 6),
    ("запястье", "ca", "+ = сгибание (пясть назад)", -5, 155, 7),
    ("путовый, перед", "fe", "+ = сгибание (копыто назад)", -35, 95, 7),
    ("бедро (зад)", "hip_p", "+ = нога вперёд", -55, 70, 5),
    ("бедро (зад)", "hip_a", "+ = нога в сторону от корпуса", -15, 40, 4),
    ("колено / стифл", "st", "+ = сгибание (голень назад)", -25, 100, 6),
    ("скакательный", "ho", "+ = сгибание (плюсна вперёд)", -8, 115, 6),
    ("путовый, зад", "hf", "+ = сгибание (копыто назад)", -35, 95, 7),
    ("хвост, основание", "t0_p", "+ = к крупу вниз/вперёд, − = вверх", -95, 25, 8),
    ("хвост, основание", "t0_y", "+ = влево", -60, 60, 10),
    ("хвост, середина", "t1_p", "+ = вперёд, − = назад-вверх", -60, 40, 8),
    ("хвост, середина", "t1_y", "+ = влево", -45, 45, 8),
    ("хвост, кончик", "t2_p", "+ = вперёд, − = назад-вверх", -60, 50, 8),
    ("хвост, кончик", "t2_y", "+ = влево", -45, 45, 8),
]
LIM = {k: (lo, hi, sg) for _, k, _, lo, hi, sg in LIMITS_TABLE}
# корпус (не сустав, но тоже варьируется): (min, max, σ_feet, σ_body)
BODY_LIM = {"pitch": (-30.0, 65.0), "roll": (-180.0, 180.0)}
BODY_SIGMA = {"feet": {"pitch": 2.5, "roll": 2.5}, "body": {"pitch": 3.0, "roll": 6.0}}
# связка стифл–скакательный (реципрокный аппарат): ho - st должно лежать в этом диапазоне
COUPLE_HO_ST = (-35.0, 50.0)

LEGS = ("FL", "FR", "HL", "HR")
FRONT_KEYS = ("sh_p", "sh_a", "el", "ca", "fe")
HIND_KEYS = ("hip_p", "hip_a", "st", "ho", "hf")
TAIL_KEYS = ("t0_p", "t0_y", "t1_p", "t1_y", "t2_p", "t2_y")
HEAD_KEYS = ("n1_p", "n1_y", "n2_p", "n2_y", "h_p", "h_y", "h_r")


def all_dofs():
    d = list(HEAD_KEYS) + list(TAIL_KEYS)
    for l in LEGS: d += [f"{l}.{k}" for k in (FRONT_KEYS if l[0] == "F" else HIND_KEYS)]
    return d


def lim_of(name):
    return LIM[name.split(".")[-1]]


# ───────────────────────── геометрия ─────────────────────────
TL = 1.00                                   # длина оси корпуса (бедро -> грудь)
ATT_NECK = np.array([0.98, 0.0, 0.15]); ATT_TAIL = np.array([-0.22, 0.0, 0.20])
ATT_SHO = np.array([0.88, 0.16, 0.0]); ATT_HIP = np.array([0.12, 0.16, -0.03])
L_NECK1, L_NECK2, L_HEAD = 0.46, 0.42, 0.58
E_N1, REL_N2, REL_H = 40 * D, 10 * D, -110 * D           # возвышение шеи 40°, затылок +10°, голова вниз (-60° абс.)
L_FR = (0.34, 0.43, 0.29, 0.18); L_HD = (0.48, 0.44, 0.30, 0.17); L_TAIL = 0.30
PHI_HUM, REL_FORE, REL_CAN_F, REL_PAS_F = -38 * D, 42 * D, 0.0, 31 * D
PHI_FEM, REL_TIB, REL_CAN_H, REL_PAS_H = 45 * D, -85 * D, 48 * D, 32 * D
T_PHI0 = -30 * D

NAMES = (["barrel", "neck1", "neck2", "head"] + [f"{l}_{s}" for l in LEGS for s in
         (("hum", "fore", "can", "pas") if l[0] == "F" else ("fem", "tib", "can", "pas"))] + ["tail0", "tail1", "tail2"])
IDX = {n: i for i, n in enumerate(NAMES)}
N = len(NAMES)
RAD = np.zeros(N)
for n, r in {"barrel": .30, "neck1": .16, "neck2": .12, "head": .095, "tail0": .035, "tail1": .03, "tail2": .03}.items(): RAD[IDX[n]] = r
for l in LEGS:
    for s, r in zip(("hum", "fore", "can", "pas") if l[0] == "F" else ("fem", "tib", "can", "pas"),
                    (.09, .065, .042, .045) if l[0] == "F" else (.11, .075, .045, .045)): RAD[IDX[f"{l}_{s}"]] = r
R_HOOF = 0.045
MASS = np.zeros(N)
for n, m in {"barrel": .58, "neck1": .05, "neck2": .035, "head": .055, "tail0": .003, "tail1": .003, "tail2": .002}.items(): MASS[IDX[n]] = m
for l in LEGS:
    for s, m in zip(("hum", "fore", "can", "pas") if l[0] == "F" else ("fem", "tib", "can", "pas"),
                    (.018, .014, .007, .006) if l[0] == "F" else (.04, .025, .01, .007)): MASS[IDX[f"{l}_{s}"]] = m
MASS /= MASS.sum()


def leg_points(P, leg, Rb):
    """5 точек ноги относительно начала тела (в мировой ориентации): крепление, локоть/стифл, запястье/скакательный, путовый, копыто."""
    s = 1.0 if leg[1] == "L" else -1.0
    g = lambda k: P.get(f"{leg}.{k}", 0.0) * D
    if leg[0] == "F":
        att = np.array([ATT_SHO[0], s * ATT_SHO[1], ATT_SHO[2]])
        R0 = Rb @ Rx(s * g("sh_a")) @ Ry(-(PHI_HUM + g("sh_p")))
        R1 = R0 @ Ry(-(REL_FORE + g("el"))); R2 = R1 @ Ry(-(REL_CAN_F - g("ca"))); R3 = R2 @ Ry(-(REL_PAS_F - g("fe")))
        L = L_FR
    else:
        att = np.array([ATT_HIP[0], s * ATT_HIP[1], ATT_HIP[2]])
        R0 = Rb @ Rx(s * g("hip_a")) @ Ry(-(PHI_FEM + g("hip_p")))
        R1 = R0 @ Ry(-(REL_TIB - g("st"))); R2 = R1 @ Ry(-(REL_CAN_H + g("ho"))); R3 = R2 @ Ry(-(REL_PAS_H - g("hf")))
        L = L_HD
    pts = [Rb @ att]
    for R, l in zip((R0, R1, R2, R3), L): pts.append(pts[-1] + R @ np.array([0, 0, -l]))
    return np.array(pts)


def body_R(P, yaw=0.0):
    return Rz(yaw) @ Ry(-P.get("pitch", 0.0) * D) @ Rx(P.get("roll", 0.0) * D)


class Frame:
    """Результат FK: капсулы A,B,r (N,3),(N,3),(N,), центр масс, 22 ключевые точки."""
    pass


def fk(P, root=(0.0, 0.0, 0.0), yaw=0.0):
    g = lambda k: P.get(k, 0.0) * D
    Rb = body_R(P, yaw); o = np.asarray(root, float)
    A = np.zeros((N, 3)); B = np.zeros((N, 3))
    W = lambda v: o + Rb @ np.asarray(v, float)
    A[0] = W((0, 0, 0)); B[0] = W((TL, 0, 0))
    # шея и голова
    Rn1 = Rb @ Rz(g("n1_y")) @ Ry(-(E_N1 + g("n1_p")))
    N0 = W(ATT_NECK); N1 = N0 + Rn1 @ (L_NECK1, 0, 0)
    Rn2 = Rn1 @ Rz(g("n2_y")) @ Ry(-(REL_N2 + g("n2_p"))); N2 = N1 + Rn2 @ (L_NECK2, 0, 0)
    Rh = Rn2 @ Rz(g("h_y")) @ Ry(-(REL_H + g("h_p"))) @ Rx(g("h_r")); NOSE = N2 + Rh @ (L_HEAD, 0, 0)
    A[1], B[1] = N0, N1; A[2], B[2] = N1, N2; A[3], B[3] = N2, NOSE
    # ноги
    legpts = {}
    for l in LEGS:
        pts = o + leg_points(P, l, Rb); legpts[l] = pts
        for k, s in enumerate(("hum", "fore", "can", "pas") if l[0] == "F" else ("fem", "tib", "can", "pas")):
            A[IDX[f"{l}_{s}"]] = pts[k]; B[IDX[f"{l}_{s}"]] = pts[k + 1]
    # хвост (если лежит на полу, не уходит под него)
    Rt = Rb @ Ry(-(T_PHI0 + g("t0_p"))) @ Rx(g("t0_y")); T0 = W(ATT_TAIL); pts = [T0]
    Rs = [Rt, Rt @ Ry(-g("t1_p")) @ Rx(g("t1_y")), None]
    Rs[2] = Rs[1] @ Ry(-g("t2_p")) @ Rx(g("t2_y"))
    for R in Rs: pts.append(pts[-1] + R @ np.array([0, 0, -L_TAIL]))
    for i in range(1, 4): pts[i] = pts[i].copy(); pts[i][2] = max(pts[i][2], 0.035)     # хвост ложится на пол
    for k in range(3): A[IDX[f"tail{k}"]] = pts[k]; B[IDX[f"tail{k}"]] = pts[k + 1]
    f = Frame(); f.A, f.B, f.r, f.Rb, f.o, f.yaw, f.legpts = A, B, RAD, Rb, o, yaw, legpts
    f.com = ((A + B) * 0.5 * MASS[:, None]).sum(0)
    f.head_R = Rh; f.nose = NOSE; f.poll = N2
    f.kp = keypoints22(f, P)
    return f


def keypoints22(f, P):
    """22 точки в порядке noctalo22-pose.yaml (мировые координаты)."""
    Rb, o, Rh = f.Rb, f.o, f.head_R; lp = f.legpts; W = lambda v: o + Rb @ np.asarray(v, float)
    H = lambda v: f.poll + Rh @ np.asarray(v, float)
    k = np.zeros((22, 3))
    k[0], k[1] = H((0.18, 0.085, 0.04)), H((0.18, -0.085, 0.04))      # l_eye, r_eye (левая = +y)
    k[2] = f.nose; k[3] = f.poll; k[4] = f.A[IDX["tail0"]]
    k[5], k[6], k[7] = lp["FL"][0], lp["FL"][2], lp["FL"][4]
    k[8], k[9], k[10] = lp["FR"][0], lp["FR"][2], lp["FR"][4]
    k[11], k[12], k[13] = lp["HL"][1], lp["HL"][2], lp["HL"][4]
    k[14], k[15], k[16] = lp["HR"][1], lp["HR"][2], lp["HR"][4]
    k[17], k[18] = H((-0.02, 0.05, 0.12)), H((-0.02, -0.05, 0.12))
    k[19] = W((0.82, 0, 0.36)); k[20] = W((0.08, 0, 0.33)); k[21] = f.B[IDX["tail2"]]
    return k


# ───────────────────────── пары капсул для самопересечений ─────────────────────────
def _build_pairs():
    tol = {}
    def setp(a, b, t): tol[(min(IDX[a], IDX[b]), max(IDX[a], IDX[b]))] = t
    names = list(NAMES)
    for i in range(N):
        for j in range(i + 1, N): tol[(i, j)] = 0.025
    for a, b in (("barrel", "neck1"), ("neck1", "neck2"), ("neck2", "head"), ("barrel", "tail0"), ("tail0", "tail1"), ("tail1", "tail2")): setp(a, b, 9)
    for l in LEGS:
        u = ("hum", "fore", "can", "pas") if l[0] == "F" else ("fem", "tib", "can", "pas")
        setp("barrel", f"{l}_{u[0]}", 9)
        for a, b in zip(u, u[1:]): setp(f"{l}_{u[u.index(a)]}", f"{l}_{b}", 9)
        # hind femur-cannon: a fully folded hind leg (lying) presses the cannon against the gaskin/thigh muscle, ~15 cm of soft overlap
        setp(f"{l}_{u[0]}", f"{l}_{u[2]}", 0.05 if l[0] == "F" else 0.17); setp(f"{l}_{u[0]}", f"{l}_{u[3]}", 0.09); setp(f"{l}_{u[1]}", f"{l}_{u[3]}", 0.06)
        for s in u[1:]: setp("barrel", f"{l}_{s}", 0.14 if l[0] == "F" else 0.22)          # нога у груди/живота: грудь мягкая
        setp("tail0", f"{l}_{u[0]}", 0.045); setp("tail1", f"{l}_{u[0]}", 0.045)
        setp("neck1", f"{l}_{u[0]}", 0.07); setp("neck2", f"{l}_{u[0]}", 0.05)
    setp("barrel", "tail1", 0.06); setp("barrel", "tail2", 0.04)
    setp("head", "neck1", 0.08); setp("head", "barrel", 0.05); setp("neck2", "barrel", 0.12); setp("neck1", "neck2", 9)
    for l in LEGS:
        u = ("hum", "fore", "can", "pas") if l[0] == "F" else ("fem", "tib", "can", "pas")
        setp("neck2", f"{l}_{u[0]}", 0.05)
    pairs = [(i, j, t) for (i, j), t in sorted(tol.items()) if t < 5]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]), np.array([p[2] for p in pairs])


PI, PJ, PTOL = _build_pairs()


def seg_dist(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1); e = (d2 * d2).sum(-1); f = (d2 * r).sum(-1); c = (d1 * r).sum(-1); b = (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > 1e-9, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0, 1), 0.0)
    t = (b * s + f) / np.maximum(e, 1e-12)
    s = np.where(t < 0, np.clip(-c / np.maximum(a, 1e-12), 0, 1), np.where(t > 1, np.clip((b - c) / np.maximum(a, 1e-12), 0, 1), s))
    t = np.clip(t, 0, 1)
    return np.linalg.norm((p1 + d1 * s[:, None]) - (p2 + d2 * t[:, None]), axis=-1)


def self_intersections(f):
    d = seg_dist(f.A[PI], f.B[PI], f.A[PJ], f.B[PJ])
    depth = (RAD[PI] + RAD[PJ]) - d - PTOL
    bad = np.where(depth > 0)[0]
    return [(NAMES[PI[b]], NAMES[PJ[b]], float(depth[b] + PTOL[b])) for b in bad]


# ───────────────────────── опора, центр масс ─────────────────────────
def hull(pts):
    pts = sorted(set(map(tuple, np.round(pts, 6))))
    if len(pts) <= 2: return [np.array(p) for p in pts]
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return [np.array(p) for p in lo[:-1] + up[:-1]]


def _pt_seg(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1); return np.linalg.norm(p - (a + ab * t))


def support_margin(pt, pts):
    """>0: точка внутри опорного многоугольника на столько метров от ближайшего ребра; <0: снаружи на столько."""
    h = hull(np.array(pts)[:, :2]) if len(pts) else []
    if not h: return -9.0
    if len(h) == 1: return -float(np.linalg.norm(pt - h[0]))
    if len(h) == 2: return -_pt_seg(pt, h[0], h[1])
    dmin = min(_pt_seg(pt, h[i], h[(i + 1) % len(h)]) for i in range(len(h)))
    inside = all((h[(i + 1) % len(h)][0] - h[i][0]) * (pt[1] - h[i][1]) - (h[(i + 1) % len(h)][1] - h[i][1]) * (pt[0] - h[i][0]) >= -1e-9 for i in range(len(h)))
    return dmin if inside else -dmin


def centroid(pts):
    h = hull(np.array(pts)[:, :2]); return np.mean(h, axis=0) if h else np.zeros(2)


# ───────────────────────── посадка на пол ─────────────────────────
PT_IDX = {"hoof": 4, "fetlock": 3, "carpus": 2, "hock": 2}
PT_R = {"hoof": R_HOOF, "fetlock": 0.05, "carpus": 0.055, "hock": 0.06}
IK_DOFS = {"F": ["sh_p", "sh_a", "el", "ca"], "H": ["hip_p", "hip_a", "st", "ho"]}


def _contact_pt(P, leg, pt, root, Rb):
    return np.asarray(root) + leg_points(P, leg, Rb)[PT_IDX[pt]]


def ik_leg(P, leg, pt, root, yaw, target, mask, iters=25, tol=0.002, frozen=()):
    """Демпфированный псевдообратный Якобиан: ведёт точку ноги к target по осям mask, углы режутся по LIM. Возвращает остаток, м."""
    Rb = body_R(P, yaw); dofs = IK_DOFS[leg[0]][:3 if PT_IDX[pt] == 2 else 4]
    dofs = [d for d in dofs if d not in frozen]; keys = [f"{leg}.{d}" for d in dofs]; mask = np.asarray(mask, bool); lam2 = 4e-5
    for _ in range(iters):
        p = _contact_pt(P, leg, pt, root, Rb); err = (np.asarray(target) - p)[mask]
        if np.linalg.norm(err) < tol: break
        J = np.zeros((mask.sum(), len(keys)))
        for c, k in enumerate(keys):
            P[k] = P.get(k, 0.0) + 0.5; q = _contact_pt(P, leg, pt, root, Rb); P[k] -= 0.5
            J[:, c] = ((q - p) / 0.5)[mask]
        step = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(J.shape[0]), err)
        for c, k in enumerate(keys):
            lo, hi, _ = lim_of(k); P[k] = float(np.clip(P.get(k, 0.0) + np.clip(step[c], -12, 12), lo, hi))
    return float(np.linalg.norm((np.asarray(target) - _contact_pt(P, leg, pt, root, Rb))[mask]))


_GROUPS = {"head": ([f"{k}" for k in ("n1_p", "n1_y", "n2_p", "n2_y", "h_p", "h_y")], ["neck1", "neck2", "head"])}
for _l in LEGS:
    _u = ("hum", "fore", "can", "pas") if _l[0] == "F" else ("fem", "tib", "can", "pas")
    _GROUPS[_l] = ([f"{_l}.{k}" for k in (FRONT_KEYS if _l[0] == "F" else HIND_KEYS)], [f"{_l}_{s}" for s in _u])
_TAILS = {IDX[f"tail{k}"] for k in range(3)}


def _pen(f, ci):
    """Штраф группы капсул: уход под пол + глубина самопересечений с её участием."""
    ci = list(ci); low = np.minimum(f.A[ci, 2], f.B[ci, 2]) - RAD[ci]
    pen = float((np.minimum(low + 0.005, 0) ** 2).sum())
    sel = np.isin(PI, ci) | np.isin(PJ, ci)
    if sel.any():
        d = seg_dist(f.A[PI[sel]], f.B[PI[sel]], f.A[PJ[sel]], f.B[PJ[sel]])
        dep = np.maximum((RAD[PI[sel]] + RAD[PJ[sel]]) - d - PTOL[sel] + 0.005, 0); pen += float((dep ** 2).sum())
    return pen


def settle(P, root, yaw, skip=(), iters=40):
    """Релаксация: свободные части (голова, ноги без опоры) сдвигаются из-под пола и из пересечений минимальным изменением углов."""
    for gname, (keys, caps) in _GROUPS.items():
        if gname in skip: continue
        ci = [IDX[c] for c in caps]
        for _ in range(iters):
            f = fk(P, root, yaw); pen = _pen(f, ci)
            if pen < 1e-6: break
            g = np.zeros(len(keys))
            for c, k in enumerate(keys):
                P[k] = P.get(k, 0.0) + 1.0; g[c] = _pen(fk(P, root, yaw), ci) - pen; P[k] -= 1.0
            gg = float(g @ g)
            if gg < 1e-12: break
            step = np.clip(-pen * g / gg, -10, 10)
            for c, k in enumerate(keys):
                lo, hi, _ = lim_of(k); P[k] = float(np.clip(P.get(k, 0.0) + step[c], lo, hi))
    return P


class Meta:
    """Описание позы для посадки и проверок."""
    def __init__(self, name, group, mode="feet", contacts=None, air_ok=(), static=True, com_tol=0.0, balance=True):
        self.name, self.group, self.mode = name, group, mode
        self.contacts = contacts or {}      # leg -> (точка, 'stance'|'touch')
        self.air_ok = set(air_ok); self.static = static; self.com_tol = com_tol; self.balance = balance


def solve(P, meta, yaw=0.0, targets_xy=None):
    """Садит позу на пол. Возвращает (Frame, P_после, root, info). info['ik_resid'] — худший остаток по контактам."""
    P = dict(P); info = {"ik_resid": 0.0, "shift": 0.0}
    if meta.mode == "body":
        f = fk(P, (0, 0, 0), yaw)
        root = np.array([0.0, 0.0, RAD[0] - min(f.A[0][2], f.B[0][2])])   # лёжа: на пол опирается корпус; всё остальное не должно уйти под пол
        P = settle(P, root, yaw)
        return fk(P, root, yaw), P, root, info
    Rb = body_R(P, yaw); cons = meta.contacts
    stance = {l: c for l, c in cons.items() if c[1] == "stance"}
    base = stance or cons
    z0 = np.mean([PT_R[c[0]] - _contact_pt(P, l, c[0], (0, 0, 0), Rb)[2] for l, c in base.items()])
    root = np.array([0.0, 0.0, z0])
    for l, (pt, kind) in cons.items():
        if targets_xy and l in targets_xy: continue
        info["ik_resid"] = max(info["ik_resid"], ik_leg(P, l, pt, root, yaw, [0, 0, PT_R[pt]], [0, 0, 1]))
    if targets_xy:                                                      # заданные точки опоры (семплер: копыта «стоят» на прежних местах)
        for l, (pt, kind) in cons.items():
            if l in targets_xy:
                tx = np.array([targets_xy[l][0], targets_xy[l][1], PT_R[pt]])
                info["ik_resid"] = max(info["ik_resid"], ik_leg(P, l, pt, root, yaw, tx, [1, 1, 1] if kind == "stance" else [0, 0, 1]))
    if meta.balance and stance:
        for it in range(4):
            f = fk(P, root, yaw)
            sup = [_contact_pt(P, l, c[0], root, Rb) for l, c in stance.items()]
            m = support_margin(f.com[:2], sup)
            if m >= 0.04: break
            tgt = centroid(sup); d = tgt - f.com[:2]
            if np.linalg.norm(d) > 0.25: d = d / np.linalg.norm(d) * 0.25
            plant = {l: _contact_pt(P, l, c[0], root, Rb)[:2].copy() for l, c in stance.items()}
            root = root + np.array([d[0], d[1], 0.0]) * (1.0 if it else 0.9); info["shift"] += float(np.linalg.norm(d))
            for l, (pt, kind) in cons.items():
                tx = np.array([plant[l][0], plant[l][1], PT_R[pt]]) if l in plant else np.array([0, 0, PT_R[pt]])
                info["ik_resid"] = max(info["ik_resid"], ik_leg(P, l, pt, root, yaw, tx, [1, 1, 1] if l in plant else [0, 0, 1]))
    P = settle(P, root, yaw, skip=set(cons))
    f = fk(P, root, yaw)
    # итоговый остаток по контактам
    res = 0.0
    for l, (pt, kind) in cons.items(): res = max(res, abs(_contact_pt(P, l, pt, root, Rb)[2] - PT_R[pt]))
    info["ik_resid"] = res
    return f, P, root, info


# ───────────────────────── проверки правдоподобия ─────────────────────────
def check(f, P, meta, info=None, root=None):
    """Возвращает список причин отказа (пусто = кадр правдоподобен)."""
    bad = []
    # 0. пределы суставов (после IK) и связка стифл–скакательный
    for k in all_dofs():
        lo, hi, _ = lim_of(k)
        if not (lo - 0.6 <= P.get(k, 0.0) <= hi + 0.6): bad.append("limits"); break
    for l in ("HL", "HR"):
        d = P.get(f"{l}.ho", 0.0) - P.get(f"{l}.st", 0.0)
        if not (COUPLE_HO_ST[0] <= d <= COUPLE_HO_ST[1]): bad.append("limits"); break
    if meta.mode == "feet" and info and info["ik_resid"] > 0.012: bad.append("ik_unreachable")
    # 1. самопересечения
    si = self_intersections(f)
    if si: bad.append("self_intersect")
    # 2. пол: ничего не уходит под пол
    low = np.minimum(f.A[:, 2], f.B[:, 2]) - RAD
    nt = [IDX[f"tail{k}"] for k in range(3)]; low[nt] = 0
    pas = [IDX[f"{l}_pas"] for l in LEGS]
    # lying (body mode): the legs under the body press into the bedding (5-15 cm of straw/shavings), so allow 7 cm (v0.10)
    ftol = 0.07 if meta.mode == "body" else 0.02
    if (np.delete(low, pas) < -ftol).any(): bad.append("body_in_floor")
    if (low[pas] < -ftol).any(): bad.append("hoof_in_floor")
    # 3. копыта: на полу или поджаты под корпус (или нога явно разрешена в воздухе в этой позе)
    ax, bx = f.A[0][:2], f.B[0][:2]; zt = (f.A[0][2] + f.B[0][2]) / 2
    for l in LEGS:
        i = IDX[f"{l}_pas"]; hz = f.B[i][2] - RAD[i]
        if hz <= 0.035: continue
        h = f.B[i]; tucked = _pt_seg(h[:2], ax, bx) <= 0.30 + (0.25 if meta.mode == "body" else 0.10) and h[2] < zt + 0.05
        if not tucked and l not in meta.air_ok: bad.append("hoof_in_air"); break
    # 4. корпус не парит: что-то должно касаться пола
    if meta.mode == "feet" and not meta.contacts: bad.append("floating")
    # 5. центр масс над опорой (только позы со стойкой на ногах)
    if meta.mode == "feet" and meta.contacts:
        sup = [f.legpts[l][PT_IDX[c[0]]] for l, c in meta.contacts.items() if c[1] == "stance"]
        if not sup: bad.append("com_outside")
        else:
            m = support_margin(f.com[:2], sup)
            if m < -(0.0 if meta.static else meta.com_tol) - 1e-6: bad.append("com_outside")
    return sorted(set(bad))
