"""Fur of the rigged horse (task 4): coat shader, relief / direction maps, coat states, eyes, hooves, strands (mane, tail, forelock, fetlock tufts).

What is shader and what is geometry:
  * Body coat = SHADER + BAKED MAPS, no hair particles (200k body strands in Cycles cost ~20x the render time, see README "Версия 0.8").
      - fur_flow / fur_tan : growth direction of the coat over the body (a vector field in rest-pose coordinates, plus the same direction as an
        angle against the UV tangent, so that the anisotropic highlight follows the skin in every pose), hair length, sweat zones, thin-skin zones;
      - fur_relief         : 16-bit height map: muscles, veins, tendons, skin folds at the joints, ribs;
      - fur_aux            : veins / folds / tendon masks.
    The maps are baked once from the analytic fields below into the UV layout of the model (assets/fur_maps/, ~10 s) and cached.
  * Shader: Principled BSDF with anisotropic highlight along the hair tangent, velvet sheen, subsurface light on ears and nostrils, hair-stretched
    micro relief, coat states (clean, matte, dust and mud, sawdust, sweat, winter).
  * Strands (curves, cheap 'ribbon' hair): mane, tail, forelock, fetlock tufts and the coronet band. They follow the skin bones, lag behind the motion
    (frames of clips) and give the labeller the points for the box and for the hair occlusion test.
"""
import os, math, random, time
import numpy as np
import bpy
from mathutils import Vector, Matrix, kdtree
import variety as vr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # project root (assets/ lives there, code in src/)
MAP_DIR = os.path.join(HERE, "assets", "fur_maps")
MAP_SIZE = int(os.environ.get("NOCTA_FUR_MAP", "2048"))
MAPS_VERSION = 4
ANISO_SIGN = -1.0       # Blender: positive anisotropy stretches the highlight along the tangent; a hair reflects a streak ACROSS its axis, so with the
                        # tangent along the hair the physical sign is negative (like grooves of brushed metal)

# ================================================================ 1. coat states
# Every state is a set of weights 0..1: gloss, dust (lower legs and belly), mud (lower legs), sawdust (stuck shavings), sweat (neck, groin, flank), winter (thick coat).
STATES = {
    "clean":   dict(ru="чистая блестящая"),
    "matte":   dict(ru="матовая"),
    "dusty":   dict(ru="пыль и грязь снизу"),
    "sawdust": dict(ru="опилки в шерсти"),
    "sweaty":  dict(ru="мокрая от пота"),
    "winter":  dict(ru="зимняя густая"),
}
STATE_SHARES = dict(clean=30, matte=18, dusty=20, sawdust=12, sweaty=8, winter=12)

def sample_state(rng, shares=None, force=None):
    """Random coat condition (all numbers 0..1). `force` pins the state name (contact sheets)."""
    shares = shares or STATE_SHARES
    name = force or rng.choices(list(shares), weights=list(shares.values()))[0]
    u = rng.uniform
    s = dict(name=name, gloss=0.6, dust=0.0, mud=0.0, sawdust=0.0, sweat=0.0, winter=0.0)
    if name == "clean":     s.update(gloss=u(0.8, 1.0), dust=u(0.0, 0.08))
    elif name == "matte":   s.update(gloss=u(0.0, 0.22), dust=u(0.08, 0.3))
    elif name == "dusty":   s.update(gloss=u(0.15, 0.45), dust=u(0.55, 1.0), mud=u(0.0, 0.9) if rng.random() < 0.6 else 0.0)
    elif name == "sawdust": s.update(gloss=u(0.2, 0.5), dust=u(0.1, 0.4), sawdust=u(0.55, 1.0))
    elif name == "sweaty":  s.update(gloss=1.0, sweat=u(0.65, 1.0), dust=u(0.0, 0.15))
    elif name == "winter":  s.update(gloss=u(0.05, 0.35), winter=u(0.7, 1.0), dust=u(0.1, 0.4), sawdust=u(0.0, 0.2) if rng.random() < 0.4 else 0.0)
    else: raise KeyError(name)
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}

def state_of(look):
    return look.get("state") or sample_state(random.Random(look.get("seed", 0) ^ 0x51a7))

# ================================================================ 2. analytic fields in the rest pose (numpy; rig units, the horse faces -Y, +X is its left)
def _ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0); return t * t * (3 - 2 * t)
def _gt(x, a, b): return _ss(x, a, b)                  # 0 below a, 1 above b
def _lt(x, a, b): return 1.0 - _ss(x, a, b)            # 1 below a, 0 above b   (a < b)
def _unit(v): return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

def regions(P):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; ax = np.abs(x)
    head = _lt(y, -1.43, -1.33)
    leg = _lt(z, 0.85, 1.0) * (1 - head)
    neck = _gt(y, -1.55, -1.45) * _lt(y, -0.62, -0.50) * _gt(z, 1.55, 1.7) * (1 - head)
    muzzle = _lt(y, -1.78, -1.72) * _gt(z, 1.74, 1.80)
    ear = _gt(z, 2.26, 2.32) * _gt(ax, 0.05, 0.08)
    return dict(x=x, y=y, z=z, ax=ax, head=head, leg=leg, neck=neck, muzzle=muzzle, ear=ear)

def flow_field(P):
    """Growth direction of the coat (unit vectors): back and down on the trunk, along the neck towards the shoulder, down the face to the muzzle,
    down the legs, up along the ears. Small smooth swirls keep it from looking combed."""
    R = regions(P); x, y, z = R["x"], R["y"], R["z"]; K = len(x); Z = np.zeros(K)
    down = 0.12 + 0.45 * (1 - _ss(z, 1.0, 1.8))
    trunk = np.stack([Z, np.ones(K), -down], 1)
    shoulder = _gt(-y, 0.45, 0.8) * _lt(z, 1.55, 1.9)                       # shoulder / chest: more downward
    trunk = trunk * (1 - shoulder[:, None]) + shoulder[:, None] * np.stack([Z, 0.55 + Z, -0.85 + Z], 1)
    neck = np.stack([Z, 0.62 + Z, -0.78 + Z], 1); head = np.stack([Z, -0.5 + Z, -0.85 + Z], 1); leg = np.stack([Z, 0.1 + Z, -1.0 + Z], 1)
    d = trunk
    d = d * (1 - R["neck"][:, None]) + R["neck"][:, None] * neck
    d = d * (1 - R["head"][:, None]) + R["head"][:, None] * head
    d = d * (1 - R["leg"][:, None]) + R["leg"][:, None] * leg
    mz = R["muzzle"]; d = d * (1 - mz[:, None]) + mz[:, None] * np.stack([Z, -1.0 + Z, -0.25 + Z], 1)
    er = R["ear"]; d = d * (1 - er[:, None]) + er[:, None] * np.stack([Z, -0.1 + Z, 1.0 + Z], 1)
    sw = np.stack([np.sin(9.1 * y + 3.7 * z + 1.3 * x), np.sin(7.3 * z - 4.1 * y), np.sin(8.7 * x + 5.3 * y + 2.0 * z)], 1) * 0.16
    return _unit(_unit(d) + sw)

def hair_length(P):
    """Length class 0..2 (1 = body coat): short and fine on muzzle, face, ears and legs; long and coarse on the belly, in the groin, at the coronet
    band and behind the fetlock (the 'brush' above the hoof), a little on the chin."""
    R = regions(P); x, y, z, ax = R["x"], R["y"], R["z"], R["ax"]
    L = np.ones(len(x))
    L = np.where(R["head"] > 0.5, 0.45, L)
    L = L * (1 - R["muzzle"]) + 0.12 * R["muzzle"]
    L = L * (1 - R["ear"]) + 0.5 * R["ear"]
    eye = np.exp(-((ax - 0.115) ** 2 / 0.05 ** 2 + (y + 1.54) ** 2 / 0.05 ** 2 + (z - 2.12) ** 2 / 0.05 ** 2)); L = L * (1 - eye) + 0.25 * eye
    chin = _lt(z, 1.86, 1.93) * R["head"] * _gt(-y, 1.55, 1.7); L = L + 0.5 * chin
    leg = R["leg"]; L = L * (1 - leg) + 0.35 * leg
    joints = np.exp(-((z - 0.62) / 0.06) ** 2) + np.exp(-((z - 0.68) / 0.06) ** 2); L = L * (1 - 0.15 * np.clip(joints, 0, 1) * leg)
    hindleg = _gt(y, 0.55, 0.7); yc = np.where(y > 0.2, 0.85, -0.8)
    behind = _gt(y - yc, -0.01, 0.05)
    L = L + leg * np.exp(-((z - 0.24) / 0.09) ** 2) * behind * (1.1 + 0.4 * hindleg)             # brush behind the fetlock
    L = L + leg * np.exp(-((z - 0.12) / 0.035) ** 2) * 1.3                                         # coronet band over the hoof
    belly = _lt(z, 1.12, 1.42) * _gt(z, 0.9, 1.0) * (1 - R["head"]); L = L + 0.6 * belly
    groin = _gt(y, 0.15, 0.5) * _lt(z, 0.95, 1.25) * _gt(z, 0.85, 0.95); L = L + 0.4 * groin
    L = L + 0.25 * R["neck"] * _lt(z, 1.9, 2.1)
    return np.clip(L, 0.05, 2.0)

def sweat_zone(P):
    """Where horses sweat first: neck sides and the throat, chest, under the saddle line (girth), flanks, groin and between the hind legs."""
    R = regions(P); x, y, z = R["x"], R["y"], R["z"]; ax = R["ax"]; s = np.zeros(len(x))
    s = np.maximum(s, _gt(y, -1.5, -1.4) * _lt(y, -0.9, -0.75) * _gt(z, 1.55, 1.75) * _lt(z, 2.2, 2.35))       # neck
    s = np.maximum(s, _gt(-y, 0.55, 0.85) * _lt(-y, 1.2, 1.35) * _lt(z, 1.55, 1.8) * _gt(z, 1.0, 1.15))        # chest
    s = np.maximum(s, 0.9 * _gt(y, -0.55, -0.4) * _lt(y, -0.15, 0.0) * _lt(z, 1.3, 1.5))                         # girth
    s = np.maximum(s, 0.9 * _gt(y, 0.0, 0.2) * _lt(y, 0.5, 0.65) * _gt(z, 1.0, 1.15) * _lt(z, 1.45, 1.65))      # flank
    s = np.maximum(s, _gt(y, 0.35, 0.55) * _gt(z, 0.8, 0.95) * _lt(z, 1.3, 1.5) * _lt(ax, 0.22, 0.3))           # groin / inner thigh
    return np.clip(s, 0, 1)

def thin_skin(P):
    """Where veins and muscle show most: face, lower legs, flanks, neck underside, belly, groin."""
    R = regions(P); x, y, z = R["x"], R["y"], R["z"]; t = np.full(len(x), 0.18)
    t = np.maximum(t, 0.95 * R["head"]); t = np.maximum(t, 0.8 * R["leg"])
    t = np.maximum(t, 0.7 * _lt(z, 1.12, 1.4) * _gt(z, 0.95, 1.05))
    t = np.maximum(t, 0.55 * _gt(y, 0.0, 0.2) * _lt(y, 0.5, 0.65) * _gt(z, 1.0, 1.15) * _lt(z, 1.45, 1.65))
    t = np.maximum(t, 0.5 * R["neck"] * _lt(z, 1.95, 2.1))
    return np.clip(t, 0, 1)

# (centre x, y, z, radius x, y, z, amplitude): muscle masses (x is the absolute value, both sides)
BLOBS = [(0.30, -0.80, 1.42, 0.12, 0.28, 0.30, 0.55), (0.20, -0.85, 1.70, 0.08, 0.25, 0.12, 0.30), (0.30, -0.50, 1.30, 0.10, 0.16, 0.18, 0.40),
         (0.17, -0.78, 0.98, 0.07, 0.08, 0.22, 0.55), (0.16, -1.02, 1.22, 0.10, 0.16, 0.20, 0.35), (0.14, -1.05, 1.95, 0.10, 0.25, 0.30, 0.35),
         (0.12, -1.25, 2.12, 0.08, 0.16, 0.20, 0.30), (0.27, 0.50, 1.62, 0.15, 0.30, 0.28, 0.60), (0.25, 0.45, 1.28, 0.12, 0.22, 0.24, 0.50),
         (0.20, 0.75, 1.28, 0.11, 0.14, 0.26, 0.45), (0.22, 0.72, 0.92, 0.07, 0.12, 0.22, 0.50), (0.12, -1.52, 1.95, 0.05, 0.10, 0.13, 0.45),
         (0.10, -1.60, 2.03, 0.03, 0.10, 0.03, 0.35)]
# veins: polylines (x, y, z) on one side, width (rig units); distance is measured in the side view, so they sit on the outer surface
VEINS = [([(0.12, -1.50, 2.02), (0.14, -1.36, 1.86), (0.15, -1.22, 1.62), (0.16, -1.06, 1.40)], 0.016),     # jugular groove
         ([(0.24, -0.88, 1.48), (0.22, -0.84, 1.15), (0.20, -0.80, 0.85)], 0.012),                           # cephalic
         ([(0.19, -0.70, 1.10), (0.19, -0.72, 0.70)], 0.010),
         ([(0.26, -0.55, 1.12), (0.27, -0.10, 1.10), (0.25, 0.30, 1.14)], 0.014),                           # belly (thoracoepigastric)
         ([(0.10, -1.62, 2.06), (0.095, -1.70, 1.98), (0.08, -1.78, 1.88)], 0.008),                          # facial
         ([(0.11, -1.58, 2.17), (0.12, -1.50, 2.19), (0.13, -1.46, 2.13)], 0.006),                           # above the eye
         ([(0.21, 0.85, 1.05), (0.22, 0.88, 0.80), (0.19, 0.90, 0.50)], 0.010), ([(0.24, 0.72, 1.00), (0.25, 0.85, 0.72)], 0.009),
         ([(0.20, 0.82, 0.55), (0.19, 0.80, 0.25)], 0.008), ([(0.18, -0.78, 0.58), (0.17, -0.78, 0.28)], 0.008)]

def _seg_dist(a, b, p):
    """Distance in the (y, z) plane from points p (K,2) to the segment a-b (2,)."""
    ab = b - a; t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1); return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)

def relief_fields(P, N):
    """Height map (0..1, 0.5 = skin level), vein, fold and tendon masks at the surface points P with outward normals N."""
    R = regions(P); x, y, z, ax = R["x"], R["y"], R["z"], R["ax"]; K = len(x); Pm = np.stack([ax, y, z], 1)
    h = np.zeros(K)
    for cx, cy, cz, rx, ry, rz, a in BLOBS:
        h += a * np.exp(-(((ax - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2))
    yz = np.stack([y, z], 1); vein = np.zeros(K); lat = _gt(np.abs(N[:, 0]), 0.25, 0.65)                  # on the side surface
    for pts, w in VEINS:
        d = np.min([_seg_dist(np.array(pts[i][1:]), np.array(pts[i + 1][1:]), yz) for i in range(len(pts) - 1)], axis=0)
        near = np.exp(-(d / w) ** 2) * lat * _gt(ax, 0.04, 0.07)
        vein = np.maximum(vein, near)
    vein *= 0.55 + 0.45 * np.sin(31 * y + 17 * z) * np.sin(13 * z - 7 * y)                                   # vein knotted, not a perfect line
    vein = np.clip(vein, 0, 1)
    leg = R["leg"] * _gt(ax, 0.08, 0.13)                                                                   # skin folds: rings across the limb near the joints
    fold = np.zeros(K); warp = 0.006 * np.sin(23 * y + 9 * x) + 0.004 * np.sin(31 * z)
    for z0, w, a, sp in ((0.61, 0.07, 1.0, 0.012), (0.68, 0.08, 1.0, 0.013), (0.22, 0.05, 0.8, 0.011)):
        ridge = 0.5 + 0.5 * np.cos(2 * np.pi * (z - z0 + warp) / sp)
        fold += a * np.exp(-((z - z0) / w) ** 2) * ridge * leg
    for (ya, za), (yb, zb), w, a in (((0.10, 1.28), (0.45, 1.02), 0.014, 0.8), ((-0.62, 1.30), (-0.50, 1.05), 0.012, 0.5)):     # flank fold, elbow
        d = _seg_dist(np.array([ya, za]), np.array([yb, zb]), yz); fold += a * np.exp(-(d / w) ** 2) * _gt(ax, 0.1, 0.18)
    fold = np.clip(fold, 0, 1)
    r_ = y + 0.6 * (1.85 - z); ribs = 0.5 + 0.5 * np.cos(2 * np.pi * r_ / 0.085)                          # rib ridges, faint
    ribs = ribs * _gt(y, -0.55, -0.4) * _lt(y, 0.3, 0.45) * _gt(z, 1.1, 1.25) * _lt(z, 1.6, 1.72)
    ytend = np.where(y > 0.2, 0.85, -0.8); tend = R["leg"] * _gt(ax, 0.08, 0.13) * _gt(z, 0.3, 0.4) * _lt(z, 0.56, 0.6) * np.exp(-((y - ytend - 0.02) / 0.03) ** 2)
    hh = 0.3 + 0.3 * np.clip(h, 0, 1.6) + 0.05 * vein - 0.012 * fold + 0.006 * ribs + 0.045 * tend
    return np.clip(hh, 0, 1), vein, fold, tend

# ================================================================ 3. baking the maps into the UV layout
def _mesh_arrays(me):
    m = me.data; nv = len(m.vertices); co = np.empty(nv * 3, np.float32); m.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    nl = len(m.loops); lv = np.empty(nl, np.int32); m.loops.foreach_get("vertex_index", lv)
    uv = np.empty(nl * 2, np.float32); m.uv_layers["UVMap"].uv.foreach_get("vector", uv); uv = uv.reshape(-1, 2)
    ls = np.empty(len(m.polygons), np.int32); lt = np.empty(len(m.polygons), np.int32); mi = np.empty(len(m.polygons), np.int32)
    m.polygons.foreach_get("loop_start", ls); m.polygons.foreach_get("loop_total", lt); m.polygons.foreach_get("material_index", mi)
    vn = np.empty(nv * 3, np.float32); m.vertex_normals.foreach_get("vector", vn); vn = vn.reshape(-1, 3)
    return co, lv, uv, ls, lt, mi, vn

def _sig(me):
    co, lv, uv, ls, lt, mi, vn = _mesh_arrays(me)
    return "%d_%d_%d_%d" % (MAPS_VERSION, MAP_SIZE, len(co), int(abs(float(uv.sum()) * 1000) % 1000000))

def bake_maps(me, force=False):
    """Bake fur_flow / fur_tan / fur_relief / fur_aux.png into assets/fur_maps/ (cached; keyed by the mesh). Returns the paths."""
    from PIL import Image
    os.makedirs(MAP_DIR, exist_ok=True); sig = _sig(me); S = MAP_SIZE
    names = ("fur_flow", "fur_tan", "fur_relief", "fur_aux")
    paths = {n: os.path.join(MAP_DIR, "%s_%s.png" % (n, sig)) for n in names}
    if not force and all(os.path.exists(p) for p in paths.values()): return paths
    t0 = time.time(); co, lv, uv, ls, lt, mi, vn = _mesh_arrays(me)
    Pm = np.zeros((S, S, 3), np.float32); Nm = np.zeros((S, S, 3), np.float32); Tm = np.zeros((S, S, 3), np.float32); mask = np.zeros((S, S), bool)
    for pi in range(len(ls)):
        if mi[pi] != 0: continue
        l0 = ls[pi]
        for k in range(1, lt[pi] - 1):
            ids = (l0, l0 + k, l0 + k + 1); q = uv[list(ids)].astype(np.float64) * S; v = lv[list(ids)]
            x0, y0 = int(max(0, math.floor(q[:, 0].min()))), int(max(0, math.floor(q[:, 1].min())))
            x1, y1 = int(min(S - 1, math.ceil(q[:, 0].max()))), int(min(S - 1, math.ceil(q[:, 1].max())))
            if x1 < x0 or y1 < y0: continue
            e1, e2 = q[1] - q[0], q[2] - q[0]; det = e1[0] * e2[1] - e1[1] * e2[0]
            if abs(det) < 1e-9: continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5); d = np.stack([gx - q[0, 0], gy - q[0, 1]], -1)
            b1 = (d[..., 0] * e2[1] - d[..., 1] * e2[0]) / det; b2 = (e1[0] * d[..., 1] - e1[1] * d[..., 0]) / det; b0 = 1 - b1 - b2
            ins = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6)
            if not ins.any(): continue
            p3 = co[v].astype(np.float64); n3 = vn[v].astype(np.float64)
            E1, E2 = p3[1] - p3[0], p3[2] - p3[0]; du = np.array([e1[0], e2[0]]); dv = np.array([e1[1], e2[1]])       # dP/du: solve in UV space
            M = np.array([[e1[0], e1[1]], [e2[0], e2[1]]]); Mi = np.linalg.inv(M); tang = Mi[0, 0] * E1 + Mi[0, 1] * E2     # dP/du
            sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            Pm[sl][ins] = (b0[..., None] * p3[0] + b1[..., None] * p3[1] + b2[..., None] * p3[2])[ins]
            Nm[sl][ins] = (b0[..., None] * n3[0] + b1[..., None] * n3[1] + b2[..., None] * n3[2])[ins]
            Tm[sl][ins] = tang; mask[sl] |= ins
    t1 = time.time()
    fill = mask.copy(); idx = np.argwhere(mask)                                                          # dilate by 8 texels (no scipy)
    for it in range(8):
        grow = np.zeros_like(fill)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(fill, (dy, dx), (0, 1)); src = np.roll(np.arange(S * S).reshape(S, S), (dy, dx), (0, 1))
            new = sh & ~fill & ~grow
            for A in (Pm, Nm, Tm): A.reshape(-1, 3)[np.flatnonzero(new)] = A.reshape(-1, 3)[src[new]]
            grow |= new
        fill |= grow
    ys, xs = np.nonzero(fill); P = Pm[ys, xs].astype(np.float64); N = _unit(Nm[ys, xs].astype(np.float64)); T = Tm[ys, xs].astype(np.float64)
    f = flow_field(P); n_ = N
    ft = _unit(f - (f * n_).sum(1, keepdims=True) * n_); tt = _unit(T - (T * n_).sum(1, keepdims=True) * n_)
    cs = (tt * ft).sum(1); sn = (np.cross(n_, tt) * ft).sum(1)
    Lh = hair_length(P) / 2.0; sw = sweat_zone(P); th = thin_skin(P)
    H, vein, fold, tend = relief_fields(P, N)
    def tex(*chs):
        a = np.zeros((S, S, len(chs)), np.float32)
        for i, c in enumerate(chs): a[ys, xs, i] = c
        return a
    flow = tex(f[:, 0] * 0.5 + 0.5, f[:, 1] * 0.5 + 0.5, f[:, 2] * 0.5 + 0.5, Lh)
    tan = tex(cs * 0.5 + 0.5, sn * 0.5 + 0.5, sw, th)
    aux = tex(vein, fold, tend, np.zeros(len(xs)))
    def save8(a, path):
        Image.fromarray((np.clip(np.flipud(a), 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
    save8(flow, paths["fur_flow"]); save8(tan, paths["fur_tan"]); save8(aux, paths["fur_aux"])
    h16 = np.zeros((S, S), np.float32); h16[ys, xs] = H
    Image.fromarray((np.clip(np.flipud(h16), 0, 1) * 65535 + 0.5).astype(np.uint16)).save(paths["fur_relief"])
    print("fur maps baked: %s (%d texels, raster %.1fs, fields %.1fs)" % (sig, len(xs), t1 - t0, time.time() - t1))
    return paths

# ================================================================ 4. node helpers
def vm(nt, op, a, b=None, s=None):
    n = nt.nodes.new("ShaderNodeVectorMath"); n.operation = op
    for i, v in ((0, a), (1, b), (3, s)):
        if v is None: continue
        if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, n.inputs[i])
        else: n.inputs[i].default_value = v
    return n.outputs[1] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs[0]

def img_node(nt, path, uv, interp="Linear"):
    n = nt.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(path, check_existing=True)
    n.image.colorspace_settings.name = "Non-Color"; n.interpolation = interp; n.extension = "EXTEND"; nt.links.new(uv, n.inputs[0]); return n

def sep(nt, col):
    s = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(col, s.inputs[0]); return s.outputs["Red"], s.outputs["Green"], s.outputs["Blue"]

def S_(r, g, b):
    f = lambda v: ((v / 255 + 0.055) / 1.055) ** 2.4 if v / 255 > 0.04045 else v / 255 / 12.92
    return (f(r), f(g), f(b))

def finish_body(nt, bsdf, g, me, look, spec, col, R, p3, x, y, z, ir_fn=None, tone=1.0):
    """Coat shader on the body material: colour `col` (value/colour socket, markings already in), anisotropic highlight along the hair, velvet sheen,
    relief from the baked maps + hair-stretched micro bump, coat states, subsurface light on ears and nostrils. g = coats.G helper."""
    st = state_of(look); M = bake_maps(me)
    uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "UVMap"; uv = uvn.outputs[0]
    fl = img_node(nt, M["fur_flow"], uv); tn = img_node(nt, M["fur_tan"], uv); rl = img_node(nt, M["fur_relief"], uv, "Cubic"); ax_ = img_node(nt, M["fur_aux"], uv)
    fr, fg, fb = sep(nt, fl.outputs[0]); cr, cg, cb = sep(nt, tn.outputs[0]); vr_, vg_, vb_ = sep(nt, ax_.outputs[0])
    hl = g.m('MULTIPLY', fl.outputs["Alpha"], 2.0)                                                     # hair length class 0..2
    hl = g.m('MULTIPLY', hl, 1.0 + 0.8 * st["winter"])
    thin = tn.outputs["Alpha"]; sweatz = cb; height = rl.outputs[0]
    # ---- hair direction -> anisotropic tangent (angle against the UV tangent, so it follows the skin in every pose)
    ng = nt.nodes.new("ShaderNodeNewGeometry"); tg = nt.nodes.new("ShaderNodeTangent"); tg.direction_type = 'UV_MAP'; tg.uv_map = "UVMap"
    N = ng.outputs["Normal"]; T = tg.outputs[0]; Bv = vm(nt, 'CROSS_PRODUCT', N, T)
    cth = g.m('SUBTRACT', g.m('MULTIPLY', cr, 2.0), 1.0); sth = g.m('SUBTRACT', g.m('MULTIPLY', cg, 2.0), 1.0)
    dirv = vm(nt, 'NORMALIZE', vm(nt, 'ADD', vm(nt, 'SCALE', T, s=cth), vm(nt, 'SCALE', Bv, s=sth)))
    nt.links.new(vm(nt, 'CROSS_PRODUCT', N, dirv), bsdf.inputs["Tangent"])      # tangent ACROSS the hair: the highlight of a hair is a streak across its axis
    # ---- micro relief stretched along the hair: noise in rest coordinates with the frequency along the growth direction divided by ELONG
    cx = nt.nodes.new("ShaderNodeCombineXYZ"); [nt.links.new(s_, cx.inputs[i]) for i, s_ in enumerate((fr, fg, fb))]
    fvec = vm(nt, 'SUBTRACT', vm(nt, 'SCALE', cx.outputs[0], s=2.0), (1.0, 1.0, 1.0))                  # growth direction in rest coordinates
    along = vm(nt, 'DOT_PRODUCT', p3, fvec)
    def streak(freq, elong):
        k = freq / elong
        tr_ = g.noise(g.scaled(p3, (freq, k, freq)), 1.0, 2.0, 0.55); lg_ = g.noise(g.scaled(p3, (freq, freq, k)), 1.0, 2.0, 0.55)
        return g.mix(R["legs"], tr_, lg_) if False else g.m('ADD', g.m('MULTIPLY', tr_, g.inv(R["legs"])), g.m('MULTIPLY', lg_, R["legs"]))
    fine = streak(520.0, 7.0); mid = streak(70.0, 6.0)
    # ---- coat states, as masks
    nz = g.noise(p3, 4.0, 3.0, 0.55); nz2 = g.noise(g.scaled(p3, (1, 1, 1), (5.2, 1.3, 7.7)), 9.0, 3.0, 0.55)
    zlow = g.lt(z, 0.35, 0.85); belly = g.mul(g.lt(z, 1.15, 1.5), g.gt(z, 0.9, 1.0), g.inv(R["head"]))
    dustm = g.m('MULTIPLY', g.mx(zlow, g.m('MULTIPLY', belly, 0.75)), g.gt(nz, 0.3, 0.6)); dustm = g.m('MULTIPLY', dustm, st["dust"])
    hind_back = g.gt(y, 0.0, 0.6)
    mudm = g.mul(g.lt(z, 0.30, 0.55), g.gt(nz2, 0.42, 0.55), g.m('ADD', 0.6, g.m('MULTIPLY', hind_back, 0.4)), st["mud"])
    cell_d, cell_sel = g.cells(p3, 300.0, 0.16)
    speck = g.mul(g.inv(g.gt(cell_d, 0.22, 0.4)), cell_sel)
    saw_gate = g.m('ADD', 0.25, g.m('MULTIPLY', g.lt(z, 1.2, 1.7), 0.75)); sawm = g.mul(speck, saw_gate, g.gt(nz, 0.25, 0.5), st["sawdust"], g.inv(R["head"]))
    sw = g.mul(g.gt(sweatz, 0.05, 0.3), g.gt(nz2, 0.1, 0.3), st["sweat"]); lather = g.mul(sw, g.gt(g.noise(p3, 14.0, 3.0, 0.6), 0.68, 0.8), g.gt(sweatz, 0.7, 0.9), 0.6 if st["sweat"] > 0.8 else 0.0)
    wint = st["winter"]
    # ---- colour
    c = col
    if wint: c = g.mix(0.25 * wint, c, vr.rgb(S_(150, 140, 125)))                                       # winter coat is duller, a little bleached
    if st["gloss"] < 0.3: c = g.mix(0.12 * (1 - st["gloss"] / 0.3), c, vr.rgb(S_(165, 150, 130)))        # matte coat: lighter, dusty bloom
    c = g.mix(g.m('MULTIPLY', dustm, 0.65), c, vr.rgb(S_(150, 128, 98)))
    c = g.mix(g.m('MULTIPLY', mudm, 0.95), c, g.mix(g.noise(p3, 40.0, 2.0), vr.rgb(S_(62, 46, 32)), vr.rgb(S_(104, 82, 58))))
    c = g.mix(g.m('MULTIPLY', sawm, 0.9), c, g.mix(g.noise(p3, 90.0, 1.0), vr.rgb(S_(176, 146, 98)), vr.rgb(S_(218, 190, 140))))
    c = g.mix(g.m('MULTIPLY', sw, 0.9), c, g.mix(0.8, c, vr.rgb((0.22, 0.16, 0.12)), 'MULTIPLY'))      # wet hair: darker, saturated
    c = g.mix(lather, c, vr.rgb(S_(235, 232, 226)))
    vein_tint = g.mul(vr_, thin, 0.10 * (1.0 - 0.6 * wint)); c = g.mix(vein_tint, c, g.mix(0.5, c, vr.rgb((0.12, 0.11, 0.2))))   # veins shine through thin skin as a bluish shadow
    if ir_fn: c = ir_fn(g, c)
    nt.links.new(c, bsdf.inputs["Base Color"])
    # ---- roughness / gloss / sheen / anisotropy
    gl = st["gloss"]
    rough = g.m('ADD', 0.62 - 0.34 * gl, g.m('MULTIPLY', g.m('SUBTRACT', hl, 1.0), 0.07))
    rough = g.m('ADD', rough, g.m('MULTIPLY', g.noise(p3, 5.0, 3.0, 0.5, 0.2), 0.14))
    rough = g.m('ADD', rough, g.m('MULTIPLY', g.mx(dustm, sawm), 0.4)); rough = g.m('ADD', rough, g.m('MULTIPLY', mudm, 0.5))
    rough = g.m('SUBTRACT', rough, g.m('MULTIPLY', sw, 0.5)); rough = g.m('SUBTRACT', rough, g.m('MULTIPLY', lather, -0.3))
    eye_d = vm(nt, 'DISTANCE', p3, (0.114, -1.536, 2.119)); eye_d2 = vm(nt, 'DISTANCE', p3, (-0.114, -1.536, 2.119))
    wet_eye = g.lt(g.m('MINIMUM', eye_d, eye_d2), 0.05, 0.085)                                              # tear film around the eye: glossy and wet
    rough = g.m('SUBTRACT', rough, g.m('MULTIPLY', wet_eye, 0.22))
    nt.links.new(g.m('MAXIMUM', rough, 0.06), bsdf.inputs["Roughness"])
    def set_(k, v):
        if k in bsdf.inputs: bsdf.inputs[k].default_value = v
    for k, v in (("Anisotropic", (0.35 + 0.5 * gl) * (1 - 0.5 * wint)), ("Specular IOR Level", 0.5), ("Sheen Roughness", 0.3 + 0.3 * wint),
                 ("Coat Weight", 0.5 * max(gl - 0.5, 0.0) * 2 if st["sweat"] == 0 else 1.0), ("Coat Roughness", 0.25), ("Coat IOR", 1.4)):
        set_(k, v)
    sheen_w = g.m('ADD', 0.30 + 0.4 * wint + 0.1 * (1 - gl), g.m('MULTIPLY', g.m('SUBTRACT', 1.0, g.m('MINIMUM', hl, 1.0)), -0.35))     # velvet edge; fine short hair gets less
    nt.links.new(g.m('MINIMUM', g.m('MAXIMUM', sheen_w, 0.0), 1.0), bsdf.inputs["Sheen Weight"])
    sc_ = g.mix(0.2, c, vr.rgb((1, 1, 1))) if not ir_fn else c; nt.links.new(sc_, bsdf.inputs["Sheen Tint"])
    # ---- subsurface glow of ears and nostrils
    ssm = g.mx(g.mul(R["ears"], R["head"], 0.3), g.mul(R["muzzle"], g.lt(z, 1.98, 2.02), 0.8))
    if "Subsurface Weight" in bsdf.inputs:
        nt.links.new(g.m('MULTIPLY', ssm, 0.55), bsdf.inputs["Subsurface Weight"]); bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.32, 0.18)
        bsdf.inputs["Subsurface Scale"].default_value = 0.012
        try: bsdf.subsurface_method = 'RANDOM_WALK_SKIN'
        except Exception: pass
    # ---- relief: macro (muscles, veins, folds from the map) then micro (hair grain, stretched along the flow; stronger on long hair, clumped when wet)
    macro = vr.nd(nt, "ShaderNodeBump", Strength=1.5, Distance=0.03, Height=height)
    grain = g.m('MULTIPLY', g.m('ADD', g.m('MULTIPLY', fine, 0.6), g.m('MULTIPLY', mid, 0.4)), g.m('ADD', 0.35, g.m('MULTIPLY', hl, 0.5)))
    grain = g.m('ADD', grain, g.m('MULTIPLY', g.m('ADD', sawm, g.m('MULTIPLY', mudm, 1.5)), 1.2))
    grain = g.m('ADD', grain, g.m('MULTIPLY', mid, g.m('MULTIPLY', sw, 1.5)))                             # wet hair sticks together in streaks
    micro = vr.nd(nt, "ShaderNodeBump", Strength=0.65 + 0.5 * wint + 0.2 * st["sweat"], Distance=0.004, Height=grain, Normal=macro.outputs[0])
    nt.links.new(micro.outputs[0], bsdf.inputs["Normal"])

# ================================================================ 5. hooves and eyes
def finish_hoof(nt, bsdf, g, p3, z, col, look, ir_fn=None):
    """Horn: growth rings and fine tubules along the wall, glossy when clean, scuffed and dusty at the bottom edge, darker sole."""
    st = state_of(look); gl = st["gloss"]
    rings = g.noise(g.scaled(p3, (6.0, 6.0, 90.0)), 1.0, 2.0, 0.5, 0.2); tub = g.noise(g.scaled(p3, (300.0, 300.0, 10.0)), 1.0, 1.0)
    c = g.mix(0.3, col, g.mix(rings, vr.rgb((0.6, 0.6, 0.6)), vr.rgb((1.25, 1.25, 1.25))), 'MULTIPLY')
    low = g.m('MULTIPLY', g.lt(z, 0.02, 0.05), g.m('MAXIMUM', st["dust"], 0.25))
    c = g.mix(g.m('MULTIPLY', low, 0.7), c, vr.rgb(S_(120, 100, 80)))
    c = g.mix(g.m('MULTIPLY', g.m('MULTIPLY', g.lt(z, 0.035, 0.07), st["mud"]), 0.9), c, vr.rgb(S_(60, 45, 32)))
    if ir_fn: c = ir_fn(g, c)
    nt.links.new(c, bsdf.inputs["Base Color"])
    nt.links.new(g.m('ADD', 0.5 - 0.22 * gl, g.m('MULTIPLY', tub, 0.12)), bsdf.inputs["Roughness"])
    for k, v in (("Coat Weight", 0.15 * gl), ("Coat Roughness", 0.2), ("Specular IOR Level", 0.5)):
        if k in bsdf.inputs: bsdf.inputs[k].default_value = v
    grain = g.m('ADD', g.m('MULTIPLY', rings, 0.7), g.m('MULTIPLY', tub, 0.3))
    nt.links.new(vr.nd(nt, "ShaderNodeBump", Strength=0.8, Distance=0.006, Height=grain).outputs[0], bsdf.inputs["Normal"])

def eye_materials(me, name, ir=False):
    """Dark iris with the horizontal slit pupil, wet cornea (thin glossy dielectric over the eye, transparent to the iris)."""
    import coats
    m = me.data; co = np.array([v.co[:] for v in m.vertices]); centres = {}
    for sl_i, sl in enumerate(me.material_slots):
        if sl.material and sl.material.name == "horse.eyes":
            pi = [p.index for p in m.polygons if p.material_index == sl_i]
            vs = sorted({v for i in pi for v in m.polygons[i].vertices}); pts = co[vs]
            for sgn in (1, -1):
                q = pts[sgn * pts[:, 0] > 0]
                if len(q): centres[sgn] = q.mean(0)
    for sl in me.material_slots:
        if not sl.material: continue
        if sl.material.name.startswith("horse.eyes"):
            mt = bpy.data.materials.new(name + "_eye"); mt.use_nodes = True; nt = mt.node_tree; bsdf = nt.nodes["Principled BSDF"]; g = coats.G(nt)
            tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); nt.links.new(tc.outputs["Generated"], mp.inputs[0])
            mn = co.min(0); mx = co.max(0); mp.inputs["Scale"].default_value = tuple(mx - mn); mp.inputs["Location"].default_value = tuple(mn)
            p3 = mp.outputs[0]
            sepx = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(p3, sepx.inputs[0]); X, Y, Z = sepx.outputs
            cL, cR = centres.get(1, np.array([0.114, -1.52, 2.12])), centres.get(-1, np.array([-0.114, -1.52, 2.12]))
            side = g.gt(X, -0.005, 0.005)                                                                         # 1 on the left eye
            cy = g.mix(side, vr.rgb((cR[1], cR[2], 0)), vr.rgb((cL[1], cL[2], 0)))
            sc = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(cy, sc.inputs[0])
            dy = g.m('SUBTRACT', Y, sc.outputs[0]); dz = g.m('SUBTRACT', Z, sc.outputs[1])
            ax = g.m('ABSOLUTE', g.m('SUBTRACT', X, g.m('ADD', g.m('MULTIPLY', side, float(cL[0]) - float(cR[0])), float(cR[0]))))
            r_iris = g.m('SQRT', g.add(g.m('POWER', dy, 2.0), g.m('POWER', dz, 2.0)))
            iris = g.lt(r_iris, 0.030, 0.036)
            pupil = g.lt(g.add(g.m('POWER', g.m('MULTIPLY', dy, 1 / 0.017), 2.0), g.m('POWER', g.m('MULTIPLY', dz, 1 / 0.0065), 2.0)), 0.8, 1.1)        # horizontal slit
            ring = g.mix(g.gt(r_iris, 0.012, 0.03), vr.rgb(S_(44, 26, 14)), vr.rgb(S_(14, 8, 5)))
            fib = g.noise(nt.nodes.new("ShaderNodeTexCoord").outputs["Object"], 160.0, 2.0, 0.5)
            col = g.mix(iris, vr.rgb(S_(40, 30, 24)), g.mix(g.m('MULTIPLY', fib, 0.5), ring, vr.rgb(S_(70, 40, 20))))
            col = g.mix(pupil, col, vr.rgb((0.004, 0.003, 0.003)))
            if ir:                                                                                            # eyeshine of the tapetum in near infrared
                col = g.mix(g.m('MULTIPLY', iris, 0.85), vr.rgb((0.1, 0.1, 0.1)), vr.rgb((0.7, 0.7, 0.7))); col = g.mix(pupil, col, vr.rgb((0.02, 0.02, 0.02)))
            nt.links.new(col, bsdf.inputs["Base Color"]); bsdf.inputs["Roughness"].default_value = 0.12
            if "Coat Weight" in bsdf.inputs: bsdf.inputs["Coat Weight"].default_value = 1.0; bsdf.inputs["Coat Roughness"].default_value = 0.0
            sl.material = mt
        elif sl.material.name.startswith("horse_cornea"):
            mt = bpy.data.materials.new(name + "_cornea"); mt.use_nodes = True; nt = mt.node_tree; nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial"); tr_ = nt.nodes.new("ShaderNodeBsdfTransparent"); gl = nt.nodes.new("ShaderNodeBsdfGlossy")
            gl.inputs["Roughness"].default_value = 0.02; lw = nt.nodes.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.3
            mx_ = nt.nodes.new("ShaderNodeMixShader"); nt.links.new(lw.outputs["Fresnel"], mx_.inputs[0]); nt.links.new(tr_.outputs[0], mx_.inputs[1]); nt.links.new(gl.outputs[0], mx_.inputs[2])
            nt.links.new(mx_.outputs[0], out.inputs[0]); sl.material = mt

# ================================================================ 6. strands (mane, tail, forelock, fetlock tufts, coronet)
NP = 9                                              # points per strand
LAG_DT = 0.1                                        # s: strands trail the rigid pose of this long ago (clips)
LAG_K = dict(mane=0.55, tail=0.6, forelock=0.35, tuft=0.15)
HAIR_RADIUS = (0.0008, 0.00025)                      # m: root and tip radius of the ribbons (kept close to the particle hair of the asset)

def _skin(me, rig):
    """Dense skin weights (vertices x deform bones) and the bone names."""
    names = [vg.name for vg in me.vertex_groups]; bones = [n for n in names if n in rig.pose.bones]; bi = {n: i for i, n in enumerate(bones)}
    W = np.zeros((len(me.data.vertices), len(bones)), np.float32)
    for v in me.data.vertices:
        for gg in v.groups:
            n = names[gg.group]
            if n in bi: W[v.index, bi[n]] = gg.weight
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9); return bones, W

def bone_mats(me, rig, bones):
    """(nbones, 4, 4): rest-pose mesh coordinates -> world coordinates for the current pose (what the armature does to a vertex)."""
    mw = np.array(me.matrix_world); rw = rig.matrix_world; rwi = rw.inverted(); mwm = me.matrix_world
    return np.array([np.array(rw @ rig.pose.bones[n].matrix @ rig.pose.bones[n].bone.matrix_local.inverted() @ rwi @ mwm) for n in bones])

def _capture(me, name):
    """Rest-pose strands of a particle system as (n, NP, 3) rest coordinates (the 'convert to curves' operator is fast)."""
    ctx = bpy.context; ctx.view_layer.objects.active = me
    for o in ctx.view_layer.objects: o.select_set(False)
    me.select_set(True); me.particle_systems.active_index = [p.name for p in me.particle_systems].index(name)
    before = set(bpy.data.objects); bpy.ops.curves.convert_from_particle_system(); o = [x for x in bpy.data.objects if x not in before][0]
    cv = o.data; pos = np.empty(len(cv.points) * 3, np.float32); cv.attributes["position"].data.foreach_get("vector", pos)
    n = len(cv.curves); pos = pos.reshape(n, -1, 3); ctx.view_layer.objects.active = me
    bpy.data.objects.remove(o); bpy.data.hair_curves.remove(cv)
    idx = np.linspace(0, pos.shape[1] - 1, NP).round().astype(int); return pos[:, idx]

def _skin_points(me, region_fn, n, rng):
    """n random points on the rest mesh (body skin only) inside a region: (points, outward normals)."""
    m = me.data; k = len(m.polygons); c = np.empty(k * 3, np.float32); nn = np.empty(k * 3, np.float32); ar = np.empty(k, np.float32); mi = np.empty(k, np.int32)
    m.polygons.foreach_get("center", c); m.polygons.foreach_get("normal", nn); m.polygons.foreach_get("area", ar); m.polygons.foreach_get("material_index", mi)
    c = c.reshape(-1, 3); nn = nn.reshape(-1, 3); ok = (mi == 0) & region_fn(c, nn)
    if not ok.any(): return np.zeros((0, 3)), np.zeros((0, 3))
    ids = np.flatnonzero(ok); sel = rng.choice(ids, n, p=ar[ids] / ar[ids].sum())
    co = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    pts = []; nrm = []
    for i in sel:
        vs = list(m.polygons[i].vertices); t = rng.choice(len(vs) - 2); tri = [vs[0], vs[t + 1], vs[t + 2]]; w = rng.dirichlet([1, 1, 1])
        pts.append((co[tri] * w[:, None]).sum(0)); nrm.append(nn[i])
    return np.array(pts), np.array(nrm)

def _arc(root, n, d0, grav, L, rng, curl=0.0):
    """Quadratic strands: start along d0 (n,3), bend towards grav; length L (n,) -> (n, NP, 3)."""
    s = np.linspace(0, 1, NP)[None, :, None]; d0 = d0 / np.linalg.norm(d0, axis=1, keepdims=True)
    P = root[:, None, :] + L[:, None, None] * (s * d0[:, None, :] + (s ** 2) * grav[None, None, :])
    if curl: ph = rng.uniform(0, 6.28, (len(root), 1)); P[:, :, 0] += curl * np.sin(s[..., 0] * 9 + ph) * s[..., 0]
    return P

class Hair:
    """Strands of one horse as Curves objects. rest: (n, NP, 3) in mesh rest coordinates, rooted on the skin: each strand follows the bones of its root
    vertex, so it moves with the skin exactly like the particle hair of the asset; in clips the strands trail behind the motion (sway)."""
    def __init__(self, name, me, rig, look, ir=False):
        rng = np.random.default_rng(look.get("seed", 1) & 0xffffffff); self.name = name; self.me = me; self.rig = rig
        self.bones, self.W = _skin(me, rig); co = np.array([v.co[:] for v in me.data.vertices])
        groups = []; self.kind = []
        for sysn, kind in (("horse.tail", "tail"), ("mane", "mane")):
            if sysn in me.particle_systems:
                a = _capture(me, sysn)
                if kind in ("mane", "tail"):                                        # the particle children are not converted: grow more thin strands round every parent
                    ch = []
                    for _ in range(5 if kind == "mane" else 3):
                        off = rng.normal(0, 1, (len(a), 1, 3)) * np.linspace(0.004, 0.02, NP)[None, :, None] * np.array([1.0, 0.3, 0.6]); ch.append(a * rng.uniform(0.95, 1.03, (len(a), 1, 1)) + off)
                    a = np.concatenate([a] + ch)
                    if kind == "mane" and look.get("mane_style") == "braided":                          # plaits: strands wind round each other
                        s = np.linspace(0, 1, NP)[None, :, None]; ph = rng.uniform(0, 6.28, (len(a), 1)); a[:, :, 0] += 0.012 * np.sin(s[..., 0] * 18 + ph) * s[..., 0]
                groups.append(a); self.kind += [kind] * len(a)
                ps = me.particle_systems[sysn]; mod = [m for m in me.modifiers if m.type == 'PARTICLE_SYSTEM' and m.particle_system == ps][0]; mod.show_render = mod.show_viewport = False
        scale = look.get("feather", {"pony": 1.2, "light": 0.8, "warmblood": 1.0, "draught": 2.4}.get(look.get("build"), 1.0)) * (1.0 + 0.8 * state_of(look)["winter"])
        # forelock: between the ears, falls over the forehead
        nf = int(230 * look.get("mane_density", 1.0))
        r, nr = _skin_points(me, lambda c, n: (np.abs(c[:, 0]) < 0.05) & (c[:, 1] > -1.58) & (c[:, 1] < -1.44) & (c[:, 2] > 2.25), nf, rng) if nf > 0 else (np.zeros((0, 3)), 0)
        if len(r) and look.get("mane_style") != "roached":
            L = rng.uniform(0.18, 0.34, len(r)) * look.get("mane", 1.0); d0 = nr * 0.8 + np.array([0, -0.45, 0.1]) + rng.normal(0, 0.12, (len(r), 3))
            groups.append(_arc(r + nr * 0.002, len(r), d0, np.array([0, -0.15, -1.1]), L, rng, curl=0.01)); self.kind += ["forelock"] * len(r)
        # fetlock brush behind the pastern and the coronet band over the hoof, per leg
        self.leg_of = []
        for lk, (xc, yc) in dict(fl=(0.19, -0.83), fr=(-0.19, -0.83), hl=(0.22, 0.79), hr=(-0.22, 0.79)).items():
            def reg(c, n, xc=xc, yc=yc): return (np.abs(c[:, 0] - xc) < 0.07) & (np.abs(c[:, 1] - yc) < 0.07) & (c[:, 2] > 0.13) & (c[:, 2] < 0.30) & ((n[:, 1] * np.sign(yc) > 0.2) | (np.abs(n[:, 0]) > 0.5))
            r, nr = _skin_points(me, reg, int(55 * scale), rng)
            if len(r):
                L = rng.uniform(0.07, 0.13, len(r)) * scale; groups.append(_arc(r + nr * 0.002, len(r), nr * 0.6 + np.array([0, np.sign(yc) * 0.3, -0.7]), np.array([0, np.sign(yc) * 0.05, -1.0]), L, rng, 0.004)); self.kind += ["tuft"] * len(r); self.leg_of += [lk] * len(r)
            def reg2(c, n, xc=xc, yc=yc): return (np.abs(c[:, 0] - xc) < 0.07) & (np.abs(c[:, 1] - yc) < 0.07) & (c[:, 2] > 0.095) & (c[:, 2] < 0.15)
            r, nr = _skin_points(me, reg2, int(70 * (0.6 + 0.4 * scale)), rng)
            if len(r):
                L = rng.uniform(0.025, 0.05, len(r)) * scale; groups.append(_arc(r + nr * 0.002, len(r), nr * 0.8 + np.array([0, 0, -0.5]), np.array([0, 0, -1.0]), L, rng)); self.kind += ["tuft"] * len(r); self.leg_of += [lk] * len(r)
        self.rest = np.concatenate(groups).astype(np.float64); self.kind = np.array(self.kind)
        # root vertex -> skin weights
        kd = kdtree.KDTree(len(co)); [kd.insert(Vector(c), i) for i, c in enumerate(co)]; kd.balance()
        self.Ws = np.array([self.W[kd.find(Vector(p))[1]] for p in self.rest[:, 0]], np.float32)
        s = np.linspace(0, 1, NP); self.lag = np.array([LAG_K[k] for k in self.kind])[:, None] * (s ** 1.3)[None, :]
        # objects: hair (mane, tail, forelock; coat's hair colour) and tufts (white or dark, per leg)
        import coats
        spec = coats.COATS[look["coat"]]; tone = look.get("tone", 1.0); hc = coats._tone(spec["hair"], tone)
        legc = coats._tone(spec.get("points", spec["body"]), tone); white = [k for k in coats.LEGS if look["legs"][k] != "none"]
        self.parts = []                                                       # (object, strand index array)
        tuft_leg = np.array(self.leg_of)
        ti = np.flatnonzero(self.kind == "tuft")
        sets = [("hair", np.flatnonzero(self.kind != "tuft"), hc)]
        wl = np.isin(tuft_leg, white) if len(tuft_leg) else np.zeros(0, bool)
        if wl.any(): sets.append(("tuft_w", ti[wl], coats.WHITE))
        if (~wl).any(): sets.append(("tuft_d", ti[~wl], legc))
        for suf, idx, colr in sets:
            cv = bpy.data.hair_curves.new(name + "_" + suf); cv.add_curves([NP] * len(idx))
            rad = cv.attributes.new("radius", 'FLOAT', 'POINT'); rr = np.tile(np.linspace(HAIR_RADIUS[0], HAIR_RADIUS[1], NP), len(idx)) * (0.5 if suf != "hair" else 1.0)
            rad.data.foreach_set("value", rr.astype(np.float32))
            if hasattr(cv, "set_types"): cv.set_types(type='CATMULL_ROM')
            ob = bpy.data.objects.new(name + "_" + suf, cv); bpy.context.scene.collection.objects.link(ob)
            m_ = bpy.data.materials.new(name + "_" + suf); m_.use_nodes = True; nt = m_.node_tree; bsdf = nt.nodes["Principled BSDF"]; g = coats.G(nt)
            hi = vr.nd(nt, "ShaderNodeHairInfo"); var = g.m('ADD', g.m('MULTIPLY', hi.outputs["Random"], 0.3), 0.85)
            c = g.mix(1.0, vr.rgb(colr), var, 'MULTIPLY')
            if ir: c = coats._ir(g, c)
            nt.links.new(c, bsdf.inputs["Base Color"]); bsdf.inputs["Roughness"].default_value = 0.55; bsdf.inputs["Specular IOR Level"].default_value = 0.25
            cv.materials.append(m_); self.parts.append((ob, idx))
        self.objs = [o for o, _ in self.parts]
        self.P = None; self.update(bone_mats(me, rig, self.bones))

    def points(self, M, M_prev=None):
        A = np.einsum('sb,bij->sij', self.Ws, M); P = np.einsum('sij,spj->spi', A[:, :3, :3], self.rest) + A[:, None, :3, 3]
        if M_prev is not None:
            B = np.einsum('sb,bij->sij', self.Ws, M_prev); Pp = np.einsum('sij,spj->spi', B[:, :3, :3], self.rest) + B[:, None, :3, 3]
            P = P + self.lag[:, :, None] * (Pp - P)
        return P

    def update(self, M, M_prev=None):
        """Place the strands for the bone matrices M of this pose (M_prev: the pose LAG_DT earlier, strands trail towards it)."""
        self.P = self.points(M, M_prev)
        for ob, idx in self.parts:
            ob.data.attributes["position"].data.foreach_set("vector", self.P[idx].reshape(-1).astype(np.float32)); ob.data.update_tag()

    # ---- what the labeller needs (world coordinates)
    def sel(self, kind): return np.flatnonzero(self.kind == kind)
    def tail_tips(self): return self.P[self.sel("tail"), -1]
    def box_points(self):
        """Few points per strand for the box and the in-wall test: every 4th tail strand, mane parents, forelock, every 2nd tuft; 5 points each."""
        k = self.kind; take = np.zeros(len(k), bool); n = np.arange(len(k))
        take |= (k == "tail") & (n % 4 == 0); take |= (k == "mane") & (n % 4 == 0); take |= (k == "forelock"); take |= (k == "tuft") & (n % 2 == 0)
        return self.P[take][:, 2::2].reshape(-1, 3)
    def dense_points(self):
        """All points of the tail and mane parents (every 3rd strand), forelock: strand ids for the occlusion test."""
        k = self.kind; n = np.arange(len(k)); take = (((k == "tail") | (k == "mane")) & (n % 3 == 0)) | (k == "forelock")
        ids = np.flatnonzero(take); return self.P[ids].reshape(-1, 3), np.repeat(ids, NP)
