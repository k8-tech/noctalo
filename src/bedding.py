"""Relief bedding for natural frames: an uneven ground mesh plus real straw / hay strands, wood shavings or soil clods.
build(rng, kind, hx, hy) fills the rectangle +-hx, +-hy at floor level 0. Heights stay within about 6 cm, so hooves sink in only a little."""
import bpy, numpy as np
from mathutils import Vector, noise as mnoise

KINDS = {"straw": 3, "hay": 2, "soil": 2, "soil_hay": 2, "shavings": 2, "chopped": 0}
def _lin(c): return tuple((v / 255.0) ** 2.2 for v in c)
GROUND = {"straw": ((92, 72, 42), (150, 122, 70)), "hay": ((82, 66, 40), (138, 112, 68)), "soil": ((74, 54, 38), (128, 100, 70)),
          "soil_hay": ((76, 56, 39), (128, 100, 70)), "shavings": ((156, 124, 82), (192, 160, 110)),
          "chopped": ((108, 80, 48), (172, 136, 88))}
CHOP = [(204, 168, 112), (174, 138, 88), (222, 194, 142), (142, 108, 68), (112, 84, 52), (188, 156, 108)]
STRAW = [(214, 182, 108), (190, 154, 86), (230, 204, 140), (158, 124, 68), (122, 96, 56)]
HAY = [(166, 146, 88), (188, 164, 102), (134, 126, 70), (208, 182, 118), (128, 102, 60)]
WOOD = [(206, 172, 120), (194, 158, 106), (216, 186, 134), (180, 144, 96), (168, 132, 86)]
SOIL = [(106, 80, 56), (92, 68, 47), (124, 96, 68), (82, 61, 43)]

PATCH = [None]                                                 # (offset, strength) of the dark damp patches, None = no patches
def _patched(nt, color_socket):
    """Darken a colour by large soft world-space patches (damp and trodden places, the same for ground, stalks and flakes)."""
    off, strength = PATCH[0]
    g = nt.nodes.new("ShaderNodeNewGeometry"); mp = nt.nodes.new("ShaderNodeMapping"); nt.links.new(g.outputs["Position"], mp.inputs[0])
    mp.inputs["Location"].default_value = (off, -off, 0); mp.inputs["Scale"].default_value = (1, 1, 0)
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 1.25; n.inputs["Detail"].default_value = 5.0; n.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp.outputs[0], n.inputs["Vector"])
    r = nt.nodes.new("ShaderNodeValToRGB"); e = r.color_ramp.elements; e[0].position, e[1].position = 0.42, 0.62
    k = 1.0 - strength; e[0].color, e[1].color = (k, k * 0.94, k * 0.86, 1), (1.12, 1.1, 1.08, 1); nt.links.new(n.outputs["Fac"], r.inputs[0])
    m = nt.nodes.new("ShaderNodeMixRGB"); m.blend_type = 'MULTIPLY'; m.inputs[0].default_value = 1.0
    nt.links.new(r.outputs[0], m.inputs[2])
    if isinstance(color_socket, tuple): m.inputs[1].default_value = color_socket
    else: nt.links.new(color_socket, m.inputs[1])
    return m.outputs[0]

def _mat(name, col, rough=0.85):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*_lin(col), 1); b.inputs["Roughness"].default_value = rough; b.inputs["Specular IOR Level"].default_value = 0.2
    if PATCH[0]: m.node_tree.links.new(_patched(m.node_tree, (*_lin(col), 1)), b.inputs["Base Color"])
    return m

def _link(name, data):
    o = bpy.data.objects.new(name, data); bpy.context.scene.collection.objects.link(o); return o

DENTS = []                                                     # hoof prints: (x, y, radius, depth)
HALF = [1.8, 1.8]                                              # half size of the stall being built (for the banks along the walls)
def _heights(x, y, off, amp):
    """Heaps (40 cm), lumps (12 cm) and crumbs (4 cm); metres above the floor."""
    f = lambda s, k: np.array([mnoise.noise(Vector((a * s + off, b * s - off, k))) for a, b in zip(x, y)])
    d = np.minimum(HALF[0] - np.abs(x), HALF[1] - np.abs(y)); bank = 0.11 * np.exp(-(np.clip(d, 0, None) / 0.22) ** 2) * np.clip(0.8 + f(1.7, 11.0), 0, 1.4)
    h = (0.018 + amp * (0.038 * f(2.5, 0.0) + 0.018 * f(8.0, 3.0) + 0.006 * f(25.0, 7.0)))
    z = np.clip(h, 0.002, 0.07)
    for px, py, pr, pd in DENTS:
        q = np.hypot(x - px, y - py) / pr; z = z - pd * np.exp(-q ** 4) + 0.35 * pd * np.exp(-((q - 1.25) / 0.3) ** 2)
    return np.clip(z, 0.001, 0.09) + bank

def _ground(kind, hx, hy, off, amp, rng):
    nx, ny = int(2 * hx / 0.022) + 1, int(2 * hy / 0.022) + 1
    X, Y = np.meshgrid(np.linspace(-hx, hx, nx), np.linspace(-hy, hy, ny)); x, y = X.ravel(), Y.ravel(); z = _heights(x, y, off, amp)
    i = np.arange(nx * ny).reshape(ny, nx); F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("bed_ground"); me.from_pydata(np.stack([x, y, z], 1).tolist(), [], F.tolist())
    m = bpy.data.materials.new("bed_ground"); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    pos = nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    def noise(s):
        n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = s; n.inputs["Detail"].default_value = 5.0; nt.links.new(pos, n.inputs["Vector"]); return n.outputs["Fac"]
    ramp = nt.nodes.new("ShaderNodeValToRGB"); e = ramp.color_ramp.elements; e[0].position, e[1].position = 0.35, 0.68
    e[0].color, e[1].color = (*_lin(GROUND[kind][0]), 1), (*_lin(GROUND[kind][1]), 1)
    nt.links.new(noise(9.0), ramp.inputs[0]); nt.links.new(_patched(nt, ramp.outputs[0]) if PATCH[0] else ramp.outputs[0], b.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 1.0; bump.inputs["Distance"].default_value = 0.012
    nt.links.new(noise(60.0), bump.inputs["Height"]); nt.links.new(bump.outputs[0], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.95; b.inputs["Specular IOR Level"].default_value = 0.15
    me.materials.append(m); _link("bed_ground", me)

def _scatter(n, hx, hy, rng):
    return rng.uniform(-hx + 0.02, hx - 0.02, n), rng.uniform(-hy + 0.02, hy - 0.02, n)

def _strands(name, palette, n, length, radius, hx, hy, off, amp, rng):
    """Bent blades lying on the ground in all directions, a few sticking up; one Curves object per colour."""
    for k, col in enumerate(palette):
        m = n // len(palette); x, y = _scatter(m, hx, hy, rng); z = _heights(x, y, off, amp)
        a = rng.uniform(0, 2 * np.pi, m); L = rng.uniform(*length, m); lift = np.abs(rng.normal(0, 0.12, m)); s = np.linspace(-0.5, 0.5, 4)
        bend = rng.normal(0, 0.18, m)[:, None] * (s[None, :] ** 2) * L[:, None]
        P = np.zeros((m, 4, 3))
        P[..., 0] = x[:, None] + np.cos(a)[:, None] * s * L[:, None] - np.sin(a)[:, None] * bend
        P[..., 1] = y[:, None] + np.sin(a)[:, None] * s * L[:, None] + np.cos(a)[:, None] * bend
        P[..., 2] = z[:, None] + rng.uniform(0.001, 0.014, m)[:, None] + (s[None, :] + 0.5) * (lift * L * 0.5)[:, None]
        P[..., 0] = np.clip(P[..., 0], -hx, hx); P[..., 1] = np.clip(P[..., 1], -hy, hy)
        cv = bpy.data.hair_curves.new(f"{name}{k}"); cv.add_curves([4] * m)
        cv.attributes["position"].data.foreach_set("vector", P.reshape(-1).astype(np.float32))
        rad = cv.attributes.new("radius", 'FLOAT', 'POINT'); rr = (rng.uniform(0.6, 1.4, m)[:, None] * radius * np.array([0.8, 1.0, 1.0, 0.6])).reshape(-1)
        rad.data.foreach_set("value", rr.astype(np.float32))
        cv.materials.append(_mat(f"{name}{k}_m", col, 0.6)); _link(f"{name}{k}", cv)

PHI = (1 + 5 ** 0.5) / 2
ICO_V = np.array([(-1, PHI, 0), (1, PHI, 0), (-1, -PHI, 0), (1, -PHI, 0), (0, -1, PHI), (0, 1, PHI), (0, -1, -PHI), (0, 1, -PHI), (PHI, 0, -1), (PHI, 0, 1), (-PHI, 0, -1), (-PHI, 0, 1)]) / (1 + PHI * PHI) ** 0.5
ICO_F = np.array([(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)])
def _chips(name, palette, n, size, flat, hx, hy, off, amp, rng):
    """Small irregular solids (shaving flakes when flat, soil clods when not): one mesh per colour."""
    if flat < 1.0: base = np.array([(1, 0, 0), (0.1, 0.6, 0), (-1, 0.1, 0), (-0.1, -0.6, 0), (0, 0, 1)], float); faces = np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
    else: base, faces = ICO_V, ICO_F
    nv = len(base)
    for k, col in enumerate(palette):
        m = n // len(palette); x, y = _scatter(m, hx, hy, rng); z = _heights(x, y, off, amp)
        r = rng.uniform(*size, m)[:, None, None]; V = base[None] * r * rng.uniform(0.65, 1.35, (m, nv, 3)); V[..., 2] *= flat if flat < 1.0 else 0.7
        a = rng.uniform(0, 2 * np.pi, m); t = rng.normal(0, 0.45, m)
        c, s = np.cos(t)[:, None], np.sin(t)[:, None]; vx, vz = V[..., 0] * c - V[..., 2] * s, V[..., 0] * s + V[..., 2] * c
        c, s = np.cos(a)[:, None], np.sin(a)[:, None]; V = np.stack([vx * c - V[..., 1] * s, vx * s + V[..., 1] * c, vz], -1)
        V += np.stack([x, y, z + 0.002], 1)[:, None, :]
        F = (faces[None] + nv * np.arange(m)[:, None, None]).reshape(-1, 3)
        me = bpy.data.meshes.new(f"{name}{k}"); me.from_pydata(V.reshape(-1, 3).tolist(), [], F.tolist()); me.materials.append(_mat(f"{name}{k}_m", col, 0.9)); _link(f"{name}{k}", me)

def hay_tuft(rng, p, radius, hx, hy, height=0.07):
    """Loose long hay lying in a flat heap."""
    r = np.random.default_rng(rng.randrange(1 << 30))
    for k, col in enumerate([(186, 156, 96), (204, 178, 118), (150, 124, 74), (168, 146, 86)]):
        m = int(420 * (radius / 0.4) ** 2); a = r.uniform(0, 2 * np.pi, m); d = np.abs(r.normal(0, radius * 0.55, m)); t = r.uniform(0, 2 * np.pi, m)
        x, y = p[0] + d * np.cos(a), p[1] + d * np.sin(a); L = r.uniform(0.1, 0.28, m); s = np.linspace(-0.5, 0.5, 4)
        P = np.zeros((m, 4, 3)); bend = r.normal(0, 0.25, m)[:, None] * s[None, :] ** 2 * L[:, None]
        P[..., 0] = np.clip(x[:, None] + np.cos(t)[:, None] * s * L[:, None] - np.sin(t)[:, None] * bend, -hx, hx)
        P[..., 1] = np.clip(y[:, None] + np.sin(t)[:, None] * s * L[:, None] + np.cos(t)[:, None] * bend, -hy, hy)
        P[..., 2] = 0.045 + height * np.exp(-(d / radius) ** 2)[:, None] * r.uniform(0.2, 1.0, m)[:, None] + r.normal(0, 0.012, (m, 4))
        cv = bpy.data.hair_curves.new(f"tuft{k}"); cv.add_curves([4] * m)
        cv.attributes["position"].data.foreach_set("vector", P.reshape(-1).astype(np.float32))
        cv.attributes.new("radius", 'FLOAT', 'POINT').data.foreach_set("value", np.tile([0.0012, 0.0015, 0.0014, 0.0008], m).astype(np.float32))
        cv.materials.append(_mat(f"tuft{k}_m", col, 0.55)); _link(f"tuft{k}", cv)

def build(rng, kind, hx, hy, cx=0.0, density=1.0, footprints=False, cy=0.0):
    r = np.random.default_rng(rng.randrange(1 << 30)); off = float(r.uniform(0, 50)); amp = {"soil": 1.5, "soil_hay": 1.4, "straw": 1.3, "hay": 1.1, "shavings": 0.9, "chopped": 1.0}[kind]
    before = set(bpy.data.objects); DENTS.clear(); PATCH[0] = (float(r.uniform(0, 40)), float(r.uniform(0.38, 0.55))) if kind == "chopped" else None
    A = (2 * hx) * (2 * hy) * density                          # counts per square metre, so every stall has the same density
    HALF[:] = hx, hy
    if footprints:                                             # trodden places: groups of round hoof prints
        for _ in range(int(r.integers(7, 13))):
            c = r.uniform((-hx + 0.4, -hy + 0.4), (hx - 0.4, hy - 0.4))
            for _ in range(int(r.integers(1, 4))): q = c + r.normal(0, 0.16, 2); DENTS.append((float(q[0]), float(q[1]), float(r.uniform(0.06, 0.1)), float(r.uniform(0.018, 0.034))))
    _ground(kind, hx, hy, off, amp, r)
    a = (hx, hy, off, amp, r)
    if kind == "chopped":                                      # fine chopped straw and wood flakes, a little long straw on top
        _strands("bed_chop", CHOP, int(5200 * A), (0.012, 0.05), 0.0019, *a); _chips("bed_flake", CHOP, int(2200 * A), (0.005, 0.014), 0.3, *a)
        _strands("bed_long", HAY[:3], int(120 * A), (0.07, 0.2), 0.0011, *a)
    elif kind == "straw": _strands("bed_straw", STRAW, int(2200 * A), (0.07, 0.24), 0.0022, *a)
    elif kind == "hay": _strands("bed_hay", HAY, int(3200 * A), (0.05, 0.17), 0.0014, *a)
    elif kind == "shavings": _chips("bed_shav", WOOD, int(4200 * A), (0.006, 0.017), 0.3, *a)
    else:
        _chips("bed_crumb", SOIL, int(1500 * A), (0.004, 0.012), 1.0, *a); _chips("bed_clod", SOIL, int(60 * A), (0.015, 0.038), 1.0, *a)
        if kind == "soil_hay": _strands("bed_hay", HAY[:3] + STRAW[:2], int(650 * A), (0.06, 0.18), 0.0017, *a)
        else: _strands("bed_bits", STRAW[3:], int(90 * A), (0.03, 0.09), 0.0015, *a)
    for o in set(bpy.data.objects) - before: o.location.x += cx; o.location.y += cy
    DENTS.clear(); PATCH[0] = None
