"""Сэмплер поз: база -> (интерполяция с соседней базовой позой) -> (зеркало) -> шум по суставам в пределах LIMITS -> посадка на пол -> проверки."""
import json, math, random
from collections import Counter
import numpy as np
from . import horse_skel as hs, base_poses as bp

# ── параметры (доли датасета и поведение сэмплера) ──
DIST = {"stand": 0.45, "eat": 0.15, "lie": 0.25, "trans": 0.15}   # доли групп
P_INTERP = 0.6          # вероятность интерполяции с соседней базовой позой
P_MIRROR = 0.5          # вероятность зеркалить базовую позу
NOISE_SCALE = 1.0       # множитель σ шума из таблицы суставов


def _neighbors():
    nb = {n: set() for n in bp.ORDER}
    for n in bp.ORDER:
        g = bp.POSES[n][1].group
        nb[n] |= {m for m in bp.ORDER if bp.POSES[m][1].group == g and m != n}
    for ch in bp.CHAINS:
        for a, b in zip(ch, ch[1:]): nb[a].add(b); nb[b].add(a)
    # never blend a sternal and a lateral lying pose (or anything across a >30 deg body roll): the halfway pose is a horse
    # half-rolled onto its side with the legs in the air, which real horses do not hold (v0.10)
    roll = {n: float(bp.POSES[n][0].get("roll", 0.0)) for n in bp.ORDER}
    for n in nb: nb[n] = {m for m in nb[n] if abs(roll[n] - roll[m]) <= 30.0}
    return {k: sorted(v) for k, v in nb.items()}


NB = _neighbors()
GROUP_POSES = {g: [n for n in bp.ORDER if bp.POSES[n][1].group == g] for g in DIST}


def get_pose(name, mirrored=False):
    d, m = bp.POSES[name]
    return bp.mirror(d, m) if mirrored else (dict(d), m)


def add_noise(P, meta, rng, scale=NOISE_SCALE):
    P = dict(P)
    for k in hs.all_dofs():
        lo, hi, sg = hs.lim_of(k)
        P[k] = float(np.clip(P.get(k, 0.0) + rng.gauss(0, sg * scale), lo, hi))
    sg = hs.BODY_SIGMA[meta.mode]
    for k in ("pitch", "roll"):
        lo, hi = hs.BODY_LIM[k]; P[k] = float(np.clip(P.get(k, 0.0) + rng.gauss(0, sg[k] * scale), lo, hi))
    return P


def sample_one(rng, dist=None, p_interp=None, scale=None, base=None, yaw=None):
    dist = dist or DIST; p_interp = P_INTERP if p_interp is None else p_interp; scale = NOISE_SCALE if scale is None else scale
    if base is None:
        g = rng.choices(list(dist), weights=list(dist.values()))[0]; base = rng.choice(GROUP_POSES[g])
    mir = rng.random() < P_MIRROR
    dA, mA = get_pose(base, mir); other, t = None, 0.0
    if rng.random() < p_interp and NB[base]:
        other = rng.choice(NB[base]); dB, mB = get_pose(other, mir)
        t = rng.uniform(0, 1) if bp.POSES[other][1].group == mA.group else rng.uniform(0, 0.5)   # группа кадра = группа базы
        keys = set(dA) | set(dB) | {"pitch", "roll"}
        dA = {k: dA.get(k, 0.0) * (1 - t) + dB.get(k, 0.0) * t for k in keys}
        if t > 0.5: mA = mB
    P = add_noise(dA, mA, rng, scale)
    yaw = rng.uniform(-math.pi, math.pi) if yaw is None else yaw
    f, P2, root, info = hs.solve(P, mA, yaw)
    bad = hs.check(f, P2, mA, info)
    rec = dict(base=base, other=other, t=round(t, 3), mirrored=mir, group=bp.POSES[base][1].group, yaw=round(yaw, 4),
               root=[round(float(x), 4) for x in root], dofs={k: round(v, 2) for k, v in P2.items()})
    return f, mA, bad, rec


def generate(n, seed=0, dist=None, **kw):
    """Набирает ровно n принятых кадров с точными долями групп (квоты); отброшенные считает по причинам и группам."""
    dist = dist or DIST; tot = sum(dist.values()); rng = random.Random(seed)
    quota = {g: int(round(n * w / tot)) for g, w in dist.items()}; quota[max(dist, key=dist.get)] += n - sum(quota.values())
    acc, rej, rej_g, acc_g, att = [], Counter(), Counter(), Counter(), 0
    while any(acc_g[g] < q for g, q in quota.items()):
        g = rng.choice([g for g, q in quota.items() if acc_g[g] < q]); att += 1
        f, m, bad, rec = sample_one(rng, {g: 1.0}, **kw)
        if bad:
            rej_g[g] += 1; rej["_any"] += 1
            for b in bad: rej[b] += 1
        else: acc.append((f, rec)); acc_g[g] += 1
    return acc, dict(attempts=att, rejected=rej["_any"], reasons={k: v for k, v in rej.items() if k != "_any"},
                     rejected_by_group=dict(rej_g), accepted_by_group=dict(acc_g), quota=quota)
