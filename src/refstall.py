"""Stall 26 `reference_box`, modelled on the real camera frames: plank walls with black steel strips, a low front wall with a pale top beam
and two rubber water buckets, a barred partition to the neighbour (ball toy), a window, chopped bedding with footprints and loose hay,
an aisle of interlocking pavers with wet patches, saddle pads on the front wall, grooming shelves, ropes, a filled hay net on the partition. The aisle is at -y.
The camera hangs high over a side wall and looks down."""
import math
import numpy as np
import bpy
from mathutils import Vector
import nocta_synth as ns, stalls as sl, bedding, variety as vr
from variety import Mat, nd, noise, smooth, mixc, math_, simple, cyl

REF_ID = 26
OPT = {}                     # per-frame overrides from the plan ("box"): style, sx, sy, bed, aisle, net, feeder, salt
STYLES = dict(wood=None, dark=(94, 64, 44), white=(206, 198, 180), green=(96, 120, 90), red=(146, 80, 58), weathered=(142, 136, 124), block=(168, 164, 156))
AISLES = dict(grey=None, brick=(150, 94, 74), tan=(164, 144, 114))
def lin(c): return tuple((v / 255.0) ** 2.2 for v in c)
def tint(rng, c, amt=0.12):
    k = rng.uniform(1 - amt, 1 + amt); return tuple(min(255, v * k * rng.uniform(0.97, 1.03)) for v in c)

# ---------------------------------------------------------------- materials and small geometry
def wood(rng, base, along, rough=0.7):
    """Sawn timber: grain stretched along the axis `along` (0 x, 1 y, 2 z), dark blotches, scratches, darker towards the floor."""
    M = Mat("ref_wood"); nt = M.nt; g = nt.nodes.new("ShaderNodeNewGeometry")
    mp = nd(nt, "ShaderNodeMapping"); nt.links.new(g.outputs["Position"], mp.inputs[0]); s = [60.0, 60.0, 60.0]; s[along] = 2.2
    mp.inputs["Scale"].default_value = s; mp.inputs["Location"].default_value = (rng.uniform(0, 30), rng.uniform(0, 30), rng.uniform(0, 30))
    grain = noise(nt, mp.outputs[0], 1.0, 6, 0.65, 0.6)
    col = mixc(nt, smooth(nt, grain, 0.38, 0.66), lin(tuple(v * 0.82 for v in base)), lin(tuple(min(255, v * 1.07) for v in base)))
    blot = smooth(nt, noise(nt, g.outputs["Position"], rng.uniform(1.6, 3.0), 4, 0.6, 0.5), 0.46, 0.7)
    col = mixc(nt, math_(nt, 'MULTIPLY', blot, 0.35), col, lin(tuple(v * 0.55 for v in base)))
    scr = smooth(nt, noise(nt, mp.outputs[0], 2.7, 3, 0.8, 2.0), 0.66, 0.72)
    col = mixc(nt, math_(nt, 'MULTIPLY', scr, 0.55), col, lin((214, 188, 146)))
    sp = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(g.outputs["Position"], sp.inputs[0])
    low = math_(nt, 'SUBTRACT', 1.0, smooth(nt, sp.outputs["Z"], 0.05, 0.55))
    col = mixc(nt, math_(nt, 'MULTIPLY', low, 0.55), col, lin((62, 48, 34)))
    return M.finish(col, rough=rough, bump=grain, bump_strength=0.45, spec=0.25)

def paint(rng, base, rough=0.75):
    """Painted boards or blocks: an even colour with faint soiling, scuffed and dirty towards the floor."""
    M = Mat("ref_paint"); nt = M.nt; g = nt.nodes.new("ShaderNodeNewGeometry")
    soil = smooth(nt, noise(nt, g.outputs["Position"], rng.uniform(2.0, 3.5), 5, 0.65, 0.4), 0.45, 0.72)
    col = mixc(nt, math_(nt, 'MULTIPLY', soil, 0.3), lin(base), lin(tuple(v * 0.7 for v in base)))
    sp = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(g.outputs["Position"], sp.inputs[0])
    low = math_(nt, 'SUBTRACT', 1.0, smooth(nt, sp.outputs["Z"], 0.05, 0.6))
    col = mixc(nt, math_(nt, 'MULTIPLY', low, 0.5), col, lin((92, 74, 52)))
    return M.finish(col, rough=rough, bump=noise(nt, g.outputs["Position"], 40, 4, 0.7), bump_strength=0.3, spec=0.2)

PAINTED = ("white", "green", "red")

def steel(rng): return simple("ref_steel", lin((36, 38, 46)), rng.uniform(0.35, 0.5), 0.8)

def rounded(o, width=0.012, seg=3):
    md = o.modifiers.new("bev", 'BEVEL'); md.width = width; md.segments = seg; return o

def board_wall(rng, a, b, height, base, vertical=False, thick=0.05, board=(0.15, 0.24)):
    """Wall of separate boards with real gaps, each with its own tone."""
    if OPT.get("style") == "block": return block_wall(rng, a, b, height, thick)
    L, t, n, ang = sl.seg_geom(a, b); axis = 2 if vertical else (0 if abs(t.x) > abs(t.y) else 1)
    mats = [paint(rng, tint(rng, base, 0.04)) if OPT.get("style") in PAINTED else wood(rng, tint(rng, base), axis) for _ in range(4)]
    pos, end = 0.0, L if vertical else height
    while pos < end - 0.02:
        w = min(rng.uniform(*board), end - pos); off = -thick / 2 + rng.uniform(-0.004, 0.004)
        if vertical: o = sl.wbox(a, b, pos, pos + w - 0.007, 0.0, height - rng.uniform(0, 0.006), thick, rng.choice(mats), off=off, name="ref_wall")
        else: o = sl.wbox(a, b, 0.0, L, pos, pos + w - 0.007, thick, rng.choice(mats), off=off, name="ref_wall")
        rounded(o, 0.004, 2); pos += w
    sl.wbox(a, b, 0.0, L, 0.0, height - 0.02, 0.02, simple("ref_gap", lin((38, 28, 20)), 0.95), off=-thick - 0.005, name="ref_wall")

def block_wall(rng, a, b, height, thick):
    """Painted concrete blocks in a running bond with mortar joints."""
    L = sl.seg_geom(a, b)[0]; mats = [paint(rng, tint(rng, STYLES["block"], 0.06), 0.9) for _ in range(4)]
    j, z = 0, 0.0
    while z < height - 0.02:
        q, hh = -0.2 * (j % 2), min(0.2, height - z)
        while q < L - 0.02:
            q0, q1 = max(q, 0.0), min(q + 0.4, L)
            if q1 - q0 > 0.03: rounded(sl.wbox(a, b, q0, q1 - 0.012, z, z + hh - 0.012, thick, rng.choice(mats), off=-thick / 2, name="ref_wall"), 0.006, 1)
            q += 0.4
        z += 0.2; j += 1
    sl.wbox(a, b, 0.0, L, 0.0, height - 0.02, 0.02, simple("ref_mortar", lin((110, 106, 98)), 0.95), off=-thick - 0.005, name="ref_wall")

def tube(name, pts, r, m):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r; cu.bevel_resolution = 2; cu.use_fill_caps = True
    s = cu.splines.new('POLY'); s.points.add(len(pts) - 1)
    for i, p in enumerate(pts): s.points[i].co = (p[0], p[1], p[2], 1)
    o = ns.link(bpy.data.objects.new(name, cu)); cu.materials.append(m); return o

def lathe(name, profile, m, loc, seg=40):
    V, F = [], []; n = len(profile)
    for k in range(seg):
        a = 2 * math.pi * k / seg; V += [(r * math.cos(a), r * math.sin(a), z) for r, z in profile]
    for k in range(seg):
        for i in range(n - 1):
            p, q = k * n + i, ((k + 1) % seg) * n + i; F.append((p, q, q + 1, p + 1))
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F)
    for p in me.polygons: p.use_smooth = True
    me.materials.append(m); o = ns.link(bpy.data.objects.new(name, me)); o.location = loc; return o

def bucket(rng, x, y, z, col):
    """Round rubber water bucket: rolled rim, thick wall, water inside, wire bail."""
    R, h = rng.uniform(0.17, 0.19), rng.uniform(0.27, 0.31); m = simple("ref_bucket", lin(col), rng.uniform(0.38, 0.52))
    lathe("bucket", [(0.001, -h / 2), (R * 0.76, -h / 2), (R * 0.8, -h / 2 + 0.015), (R * 0.97, h / 2 - 0.02), (R * 1.05, h / 2 - 0.008), (R * 1.05, h / 2 + 0.008),
                     (R * 0.99, h / 2 + 0.012), (R * 0.92, h / 2), (R * 0.75, -h / 2 + 0.025), (0.001, -h / 2 + 0.025)], m, (x, y, z))
    lathe("water", [(0.001, 0.0), (R * 0.89, 0.0)], simple("ref_water", lin((46, 52, 54)), 0.04), (x, y, z + h / 2 - rng.uniform(0.05, 0.11)))
    wire = simple("ref_wire", lin((196, 198, 202)), 0.28, 0.95); a = rng.uniform(-0.5, 0.5); drop = rng.uniform(0.35, 0.9)
    tube("bail", [(x + R * 1.02 * math.cos(t) * math.cos(a), y + R * 1.02 * math.cos(t) * math.sin(a) + math.sin(t) * R * drop,
                   z + h / 2 + math.sin(t) * R * (1 - drop) * 0.9) for t in np.linspace(0, math.pi, 18)], 0.0055, wire)

def pavers(rng, x0, x1, y0, y1):
    """Interlocking pavers: shaped bricks in a running bond, a few tones, wet dark patches."""
    base = AISLES.get(OPT.get("aisle")) or rng.choice([(128, 126, 124), (140, 136, 130), (112, 112, 114)]); off = rng.uniform(0, 20)
    def pm(c):
        M = Mat("ref_paver"); nt = M.nt; g = nt.nodes.new("ShaderNodeNewGeometry")
        mp = nd(nt, "ShaderNodeMapping"); nt.links.new(g.outputs["Position"], mp.inputs[0]); mp.inputs["Location"].default_value = (off, off, 0)
        fine = noise(nt, mp.outputs[0], 55, 4, 0.7)
        col = mixc(nt, fine, lin(tuple(v * 0.8 for v in c)), lin(tuple(min(255, v * 1.15) for v in c)))
        wet = smooth(nt, noise(nt, mp.outputs[0], 1.15, 4, 0.6, 0.8), 0.55, 0.64)
        col = mixc(nt, math_(nt, 'MULTIPLY', wet, 0.42), col, lin((52, 52, 54)))
        return M.finish(col, rough=math_(nt, 'SUBTRACT', 0.9, math_(nt, 'MULTIPLY', wet, 0.65)), bump=fine, bump_strength=0.5)
    w, d, e = 0.225, 0.115, 0.016; meshes = []
    X, Y = w / 2 - 0.004, d / 2 - 0.004
    top = [(-X, -Y), (-X / 3, -Y + e), (X / 3, -Y), (X, -Y + e * 0.4), (X, Y), (X / 3, Y + e), (-X / 3, Y), (-X, Y + e * 0.4)]
    for _ in range(6):
        me = bpy.data.meshes.new("paver"); V = [(x, y, -0.04) for x, y in top] + [(x, y, 0.0) for x, y in top]
        me.from_pydata(V, [], [tuple(range(8, 16))] + [(i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i) for i in range(8)]); me.materials.append(pm(tint(rng, base, 0.16))); meshes.append(me)
    j, y = 0, y0
    while y < y1:
        x = x0 + (j % 2) * w / 2
        while x < x1:
            o = ns.link(bpy.data.objects.new("paver", rng.choice(meshes))); o.location = (x, y, rng.uniform(-0.003, 0.003)); rounded(o, 0.004, 1); x += w
        y += d; j += 1
    ns.box("paver_bed", (x1 - x0 + 0.4, y1 - y0 + 0.2, 0.05), ((x0 + x1) / 2, (y0 + y1) / 2, -0.062), simple("ref_joint", lin((70, 66, 60)), 0.95))

def saddle_pad(rng, x, y, top, col):
    """Quilted pad thrown over the front wall: a curved sheet over the beam, hanging down on the aisle side."""
    w = rng.uniform(0.45, 0.65); drop = rng.uniform(0.38, 0.6)
    path = [(0.12, -0.08), (0.095, 0.04), (0.0, 0.055), (-0.08, 0.035), (-0.11, -0.08), (-0.13, -drop * 0.6), (-0.12, -drop)]
    nu = 14; n = len(path); V = []
    for i in range(nu + 1):
        u = i / nu - 0.5
        V += [(x + u * w + rng.uniform(-0.008, 0.008), y + dy + rng.uniform(-0.008, 0.008), top + dz - 0.05 * abs(u) * (j > 3) + rng.uniform(-0.006, 0.006)) for j, (dy, dz) in enumerate(path)]
    me = bpy.data.meshes.new("pad"); me.from_pydata(V, [], [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(nu) for j in range(n - 1)])
    for p in me.polygons: p.use_smooth = True
    M = Mat("ref_pad"); nt = M.nt; g = nt.nodes.new("ShaderNodeNewGeometry")
    quilt = nd(nt, "ShaderNodeTexVoronoi", Vector=g.outputs["Position"], Scale=16.0, Randomness=0.15).outputs["Distance"]
    c = mixc(nt, noise(nt, g.outputs["Position"], 30, 4, 0.7), lin(tuple(v * 0.8 for v in col)), lin(col))
    me.materials.append(M.finish(c, rough=0.92, bump=quilt, bump_strength=1.0))
    o = ns.link(bpy.data.objects.new("pad", me)); so = o.modifiers.new("s", 'SOLIDIFY'); so.thickness = 0.022; so.offset = 0
    sub = o.modifiers.new("sub", 'SUBSURF'); sub.levels = 2; sub.render_levels = 2
    tube("pad_edge", [V[i * n + n - 1] for i in range(nu + 1)], 0.008, simple("ref_bind", lin(tuple(v * 0.45 for v in col)), 0.7))

def shelf(rng, x, y_wall):
    """Grooming shelf standing against a wall: bottles, tins, brushes, folded cloths (towards -y of y_wall)."""
    z = rng.uniform(0.78, 0.92); w = rng.uniform(0.7, 1.0); d = 0.3
    rounded(ns.box("shelf", (w, d, 0.04), (x, y_wall - d / 2, z), simple("ref_shelf", lin(rng.choice([(70, 72, 78), (122, 104, 84), (48, 50, 56)])), 0.6)))
    iron = steel(rng)
    for k in (-1, 1):
        for q in (0.04, d - 0.04): ns.box("shelf_leg", (0.03, 0.03, z), (x + k * (w / 2 - 0.04), y_wall - q, z / 2), iron)
    used = []
    for _ in range(rng.randint(7, 12)):
        px = x + rng.uniform(-w / 2 + 0.07, w / 2 - 0.07); py = y_wall - rng.uniform(0.07, d - 0.06)
        if any(math.hypot(px - a, py - b) < 0.11 for a, b in used): continue
        used.append((px, py)); kind = rng.choice(["bottle", "bottle", "tin", "brush", "cloth"])
        col = rng.choice([(40, 150, 210), (226, 226, 220), (236, 196, 40), (190, 44, 36), (30, 32, 36), (60, 130, 80), (140, 120, 100)]); m = simple("ref_item", lin(col), 0.35)
        if kind == "bottle":
            r, h = rng.uniform(0.033, 0.047), rng.uniform(0.18, 0.27)
            lathe("bottle", [(0.001, 0), (r, 0), (r, h * 0.7), (r * 0.8, h * 0.8), (r * 0.35, h * 0.86), (r * 0.35, h * 0.96), (0.001, h * 0.96)], m, (px, py, z + 0.02), 20)
            cyl("cap", r * 0.42, r * 0.42, 0.03, simple("ref_cap", lin((235, 235, 230)), 0.4), (px, py, z + 0.02 + h))
        elif kind == "tin":
            r, h = rng.uniform(0.05, 0.065), rng.uniform(0.08, 0.13); rounded(cyl("tin", r, r, h, m, (px, py, z + 0.02 + h / 2), seg=24), 0.006, 2)
            cyl("lid", r * 1.03, r * 1.03, 0.018, simple("ref_lid", lin((200, 200, 204)), 0.3, 0.9), (px, py, z + 0.02 + h), seg=24)
        else:
            s = (0.16, 0.08, 0.035) if kind == "brush" else (0.17, 0.13, 0.05)
            b = rounded(ns.box(kind, s, (px, py, z + 0.02 + s[2] / 2), m), s[2] * 0.45, 3); b.rotation_euler = (0, 0, rng.uniform(0, 3.14))

def strands(name, lines, r, m):
    """Many polylines in one curve object."""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r; cu.bevel_resolution = 1
    for pts in lines:
        s = cu.splines.new('POLY'); s.points.add(len(pts) - 1)
        for i, p in enumerate(pts): s.points[i].co = (p[0], p[1], p[2], 1)
    cu.materials.append(m); return ns.link(bpy.data.objects.new(name, cu))

def hay_net(rng, p, n, col):
    """Filled hay net hanging on a wall at the point p (inward normal n): a pear-shaped bag of hay in a diamond mesh,
    gathered at the neck and tied up with its draw rope."""
    n = Vector((n[0], n[1], 0)).normalized(); t = Vector((-n.y, n.x, 0))
    R, h = rng.uniform(0.2, 0.25), rng.uniform(0.62, 0.74); z0 = rng.uniform(0.7, 0.85); ph = rng.uniform(0, 6)
    def pt(u, a, k=1.0):                       # u 0 bottom .. 1 neck, a angle round the bag
        r = R * k * max(0.05, math.sin(math.pi * min(0.97, 0.06 + 0.9 * u ** 0.8)) ** 0.75) * (1 + 0.09 * math.sin(3 * a + 7 * u + ph) + 0.06 * math.sin(5 * a - 13 * u + 2 * ph))
        q = Vector((p[0], p[1], z0 + u * h)) + n * (R * 0.72 + r * 0.72 * math.cos(a)) + t * (r * math.sin(a))
        return (q.x, q.y, q.z)
    # hay: a dull core and a few thousand stalks, some of them poking through the mesh
    nu, na = 12, 24
    V = [pt(i / nu, 2 * math.pi * j / na, 0.78) for i in range(nu + 1) for j in range(na)]
    F = [(i * na + j, i * na + (j + 1) % na, (i + 1) * na + (j + 1) % na, (i + 1) * na + j) for i in range(nu) for j in range(na)]
    me = bpy.data.meshes.new("hay_core"); me.from_pydata(V, [], F + [tuple(range(na))[::-1]]); me.materials.append(simple("ref_haycore", lin((96, 90, 52)), 0.95))
    ns.link(bpy.data.objects.new("hay_core", me))
    tones = [(172, 160, 92), (140, 140, 76), (196, 178, 116)]; lines = [[], [], []]
    for _ in range(2600):
        u, a, k = rng.uniform(0.0, 0.96), rng.uniform(0, 6.283), rng.uniform(0.76, 0.99)
        c = Vector(pt(u, a, k)); d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1.4))).normalized() * rng.uniform(0.025, 0.06)
        if rng.random() < 0.09: d = ((c - Vector(pt(u, a, 0.3))).normalized() + Vector((0, 0, rng.uniform(-0.9, 0.5)))) * rng.uniform(0.05, 0.12)
        lines[rng.randrange(3)].append([tuple(c - d * 0.5), tuple(c + d * 0.5)])
    for c, ls in zip(tones, lines): strands("hay_net_hay", ls, 0.0022, simple("ref_hay", lin(tint(rng, c, 0.08)), 0.8))
    # mesh: two families of cords spiralling opposite ways, which cross into diamonds
    N, tw = 11, rng.uniform(2.0, 2.5); cord = simple("ref_net", lin(tint(rng, col, 0.1)), 0.8)
    strands("hay_net", [[pt(float(u), 2 * math.pi * k / N + s * tw * float(u), 1.03) for u in np.linspace(0, 1, 28)] for k in range(N) for s in (-1, 1)], 0.0042, cord)
    neck = [pt(1.0, 2 * math.pi * k / 24, 1.1) for k in range(25)]
    knot = Vector((p[0], p[1], z0 + h + rng.uniform(0.2, 0.3))) + n * 0.03
    strands("hay_net_rope", [neck] + [[pt(1.0, a, 1.0), tuple(knot)] for a in (0.0, 1.6, -1.6, 3.14)], 0.007, cord)

def coil(rng, p, col, r=0.15):
    m = simple("ref_twine", lin(col), 0.6)
    for k in range(7):
        cx, cy, rr = p[0] + rng.uniform(-.07, .07), p[1] + rng.uniform(-.05, .05), r * rng.uniform(0.55, 1.1); ph = rng.uniform(0, 6)
        tube("twine", [(cx + rr * math.cos(t) * (1 + 0.2 * math.sin(3 * t + ph)), cy + rr * 0.6 * math.sin(t), 0.075 + 0.015 * math.sin(2 * t + ph)) for t in np.linspace(0, 6.28, 28)], 0.004, m)

# ---------------------------------------------------------------- the stall
class RefStall(sl.Stall):
    def camera(self, sc, rng, spec):
        """Mounts: side / side_low (over the solid window wall), back (over the back wall), corner (back corner), front_corner (aisle side, looking back)."""
        side, hx, hy = self.win_side, self.hx, self.hy; mount = spec.get("cam", "side"); U = rng.uniform
        if mount in ("side", "side_low"):
            p = (side * (hx + U(-0.12, 0.06)), U(-0.1, 0.85) * hy, U(3.7, 4.3) if mount == "side" else U(2.9, 3.2)); tg = (-side * 0.2, -0.35, 0.4)
        elif mount == "back": p = (U(-0.6, 0.6) * hx, hy + U(-0.1, 0.05), U(3.2, 4.2)); tg = (0.0, -0.3, 0.4)
        elif mount == "corner": p = (side * (hx - 0.1), hy - 0.1, U(3.1, 4.1)); tg = (-side * 0.3, -0.3, 0.4)
        else: p = (side * (hx - 0.1), -hy + 0.12, U(3.2, 4.2)); tg = (-side * 0.2, 0.3, 0.4)
        if spec.get("profile") == "cctv":                         # same mounts as the real reference camera, CCTV lens, aim and roll jittered
            tg = (tg[0] + U(-0.4, 0.4) * hx, tg[1] + U(-0.4, 0.4) * hy, U(0.0, 0.6)); roll = rng.gauss(0, 2.0)
            spec.update(mount=mount, height=round(p[2], 2), aim=[round(x, 2) for x in tg], roll=round(roll, 2))
            return vr.lens_camera(sc, p, tg, spec, roll_deg=roll)
        spec.update(mount=mount, lens="wide", fov=round(U(72, 86), 1))
        return ns.make_camera(sc, p, tg, model="rectilinear", fov_deg=spec["fov"])

    def zone_polygon(self, cam):
        """The stall plus the strip of aisle where the head can reach over the front wall."""
        keep = self.edges; out = lambda p: (p[0], p[1] - (0.95 if p[1] < 0 else 0.0))
        self.edges = [dict(e, a=out(e["a"]), b=out(e["b"])) for e in keep]
        try: return super().zone_polygon(cam)
        finally: self.edges = keep

    def populate(self, sc, rng, avoid):
        d = {}; hx, hy, h = self.hx, self.hy, self.front_h
        clear = lambda x, y, r: all(math.hypot(x - a, y - b) > ar + r for a, b, ar in avoid)
        col = rng.choice([(34, 34, 38), (40, 58, 96), (66, 98, 158), (58, 52, 50)])
        xs = [float(x) for x in np.linspace(-hx + 0.25, hx - 0.67, 20) if clear(x, -hy + 0.2, 0.15) and clear(x + 0.42, -hy + 0.2, 0.15)]
        if xs:
            x = rng.choice(xs); z = rng.uniform(h - 0.42, h - 0.3)
            for k in (0, 0.42): bucket(rng, x + k, -hy + 0.2, z, col)
            d["buckets"] = ["water", "water"]
        bs = self.bar_side                                       # on the partition: the camera faces it
        ys = [float(y) for y in np.linspace(-hy + 0.4, hy - 0.45, 12) if clear(bs * (hx - 0.25), y, 0.25) and (self.toy_y is None or abs(y - self.toy_y) > 0.42)]
        if ys and rng.random() < {True: 1.0, False: 0.0}.get(OPT.get("net"), 0.6):
            y = rng.choice(ys); hay_net(rng, (bs * (hx - 0.03), y), (-bs, 0), rng.choice([(36, 84, 160), (36, 84, 160), (44, 112, 88), (30, 30, 34)]))
            bedding.hay_tuft(rng, (bs * (hx - 0.35), y), 0.28, hx, hy); d["hay_net"] = True
        spots = [(-hx * 0.55, hy - 0.35), (hx * 0.55, hy - 0.35), (0.0, hy - 0.3), (-hx * 0.55, -hy + 0.55), (hx * 0.55, -hy + 0.55)]; rng.shuffle(spots)
        for c in spots:
            if "twine" not in d and rng.random() < 0.1 and clear(c[0], c[1], 0.2): coil(rng, c, rng.choice([(150, 36, 34), (200, 190, 160), (30, 60, 140)])); d["twine"] = True
        fx, fy = bs * (hx - 0.3), -hy + 0.32
        if OPT.get("feeder") and clear(fx, fy, 0.3) and not any(abs(fx - x - k) < 0.45 for x in xs[:0] for k in (0, 0.42)):
            fm = simple("ref_feeder", lin(rng.choice([(34, 36, 40), (30, 84, 60), (150, 40, 36), (40, 70, 130)])), 0.45)
            lathe("feeder", [(0.001, 0.0), (0.18, 0.0), (0.27, 0.2), (0.29, 0.22), (0.25, 0.22), (0.17, 0.04), (0.001, 0.04)], fm, (fx, fy, rng.uniform(0.7, 0.85)))
            lathe("feed", [(0.001, 0.07), (0.1, 0.05), (0.2, 0.0)], simple("ref_feed", lin((150, 116, 70)), 0.95), (fx, fy, rng.uniform(0.82, 0.9))); d["feeder"] = True
        if OPT.get("salt"):
            y = rng.uniform(-0.5, 0.5) * hy
            rounded(ns.box("salt", (0.1, 0.12, 0.2), (bs * (hx - 0.08), y, rng.uniform(1.05, 1.25)), simple("ref_salt", lin(rng.choice([(214, 150, 140), (226, 224, 216), (176, 92, 60)])), 0.55)), 0.03); d["salt_lick"] = True
        for _ in range(rng.randint(2, 4)):                       # loose hay in corners and along the walls
            bedding.hay_tuft(rng, (rng.choice((-1, 1)) * (hx - rng.uniform(0.3, 0.6)), rng.uniform(-hy + 0.4, hy - 0.4)), rng.uniform(0.22, 0.42), hx, hy); d["hay_pile"] = True
        if getattr(self, "hay_at", None):                        # what the horse is eating
            for r_, h_ in ((0.42, 0.14), (0.24, 0.3)): bedding.hay_tuft(rng, self.hay_at, r_, hx, hy, height=h_)
            d["hay_pile"] = True
        d["room"] = self.room; return d

def build(sc, rng, dirty=0.2):
    st = RefStall(); hx, hy = (OPT.get("sx") or rng.triangular(3.6, 4.5, 3.9)) / 2, (OPT.get("sy") or rng.triangular(3.6, 4.5, 3.9)) / 2; H = rng.uniform(3.8, 4.2)     # real boxes: 3.6 x 3.6 up to 4.5 x 4.5 m
    st.hx, st.hy, st.cx, st.cy, st.H = hx, hy, 0.0, 0.0, H; st.pid = REF_ID; st.name = "reference_box"; st.group = "reference"; st.niche = None; st.P0 = {}
    st.P = dict(nb="LR", lamps=None)
    h1 = st.front_h = rng.uniform(1.16, 1.28); side_h = rng.uniform(1.4, 1.55); top = rng.uniform(2.25, 2.45)
    bar_side = st.bar_side = rng.choice((-1, 1)); st.toy_y = None; win_side = st.win_side = -bar_side
    base = STYLES.get(OPT.get("style")) or rng.choice([(166, 118, 68), (146, 104, 66), (178, 138, 88), (128, 88, 54)])
    A, B, C, D = (-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)
    st.core_edges = []
    for a, b in ((A, B), (B, C), (C, D), (D, A)): L, t, n, ang = sl.seg_geom(a, b); st.core_edges.append((a, (n.x, n.y)))
    st.corners = [A, B, C, D]; st.mounts = ["wall"]
    st.edges = [dict(role=r, a=a, b=b, L=sl.seg_geom(a, b)[0], kind="solid", top=t) for r, a, b, t in (("front", A, B, h1), ("right", B, C, top), ("back", C, D, top), ("left", D, A, top))]
    iron = steel(rng); side_edge = {1: (B, C), -1: (D, A)}
    # front wall: pale beam on top, posts
    board_wall(rng, A, B, h1, base, thick=0.07)
    beam = wood(rng, rng.choice([(196, 166, 120), (180, 152, 112), (170, 160, 138)]), 0, 0.62)
    rounded(ns.box("front_beam", (2 * hx + 0.1, 0.13, 0.08), (0, -hy - 0.035, h1 + 0.03), beam), 0.015)
    for x in (-hx + 0.04, hx - 0.04): rounded(ns.box("post", (0.11, 0.11, h1 + 0.2), (x, -hy - 0.02, (h1 + 0.2) / 2), wood(rng, base, 2)))
    # partition with bars to the neighbour
    a, b = side_edge[bar_side]; L, t, n, ang = sl.seg_geom(a, b)
    board_wall(rng, a, b, side_h, base)
    sl.bars(a, b, 0.0, L, side_h, top, iron, rng.uniform(0.095, 0.12), 0.011, rails=(0.0, 1.0), name="ref_bars", rail_w=0.05)
    for s in (0.03, L * rng.uniform(0.4, 0.6), L - 0.03): sl.wbox(a, b, s - 0.025, s + 0.025, 0.0, side_h, 0.016, iron, off=0.012, name="strip")
    sl.wbox(a, b, 0, L, side_h - 0.02, side_h + 0.025, 0.07, iron, off=-0.02, name="cap")
    if rng.random() < 0.55:
        p = Vector(a) + t * (L * rng.uniform(0.15, 0.85)) + n * 0.16; st.toy_y = p.y; bz = side_h + rng.uniform(0.28, 0.5)
        ball = ns.sphere("toy", 0.12, (p.x, p.y, bz), simple("ref_toy", lin(rng.choice([(52, 66, 118), (180, 40, 46), (40, 110, 80)])), 0.35))
        for poly in ball.data.polygons: poly.use_smooth = True
        sm = ball.modifiers.new("sub", 'SUBSURF'); sm.levels = 2; sm.render_levels = 2
        tube("toy_rope", [(p.x, p.y, bz + 0.1), (p.x - n.x * 0.13, p.y - n.y * 0.13, top)], 0.006, iron)
    # solid side wall with steel strips and the window
    a, b = side_edge[win_side]; L, t, n, ang = sl.seg_geom(a, b)
    wz0, wh, ww = rng.uniform(1.65, 1.9), rng.uniform(0.45, 0.6), rng.uniform(0.7, 1.0); s0 = rng.uniform(0.5, L - 0.5 - ww)
    board_wall(rng, a, b, wz0, base, vertical=rng.random() < 0.5)
    mm = paint(rng, base) if OPT.get("style") in PAINTED + ("block",) else wood(rng, tint(rng, base), 0 if abs(t.x) > abs(t.y) else 1)
    for q0, q1, z0, z1 in ((0, s0, wz0, top), (s0 + ww, L, wz0, top), (s0, s0 + ww, wz0 + wh, top)):
        if z1 - z0 > 0.02: sl.wbox(a, b, q0, q1, z0, z1, 0.05, mm, off=-0.025, name="ref_wall")
    for q0, q1, z0, z1 in ((s0 - 0.04, s0 + ww + 0.04, wz0 - 0.04, wz0), (s0 - 0.04, s0 + ww + 0.04, wz0 + wh, wz0 + wh + 0.04), (s0 - 0.04, s0, wz0, wz0 + wh), (s0 + ww, s0 + ww + 0.04, wz0, wz0 + wh)):
        sl.wbox(a, b, q0, q1, z0, z1, 0.09, iron, off=-0.015, name="win_frame")
    for s in (0.04, L * rng.uniform(0.35, 0.65), L - 0.04): sl.wbox(a, b, s - 0.022, s + 0.022, 0.0, top, 0.014, iron, off=0.012, name="strip")
    z = rng.uniform(1.05, 1.35); sl.wbox(a, b, 0, L, z, z + 0.045, 0.016, iron, off=0.012, name="strip")
    c = Vector(a) + t * (s0 + ww / 2)
    st.room = dict(height=H, ceiling=False, window=dict(wall="right" if win_side > 0 else "left", w=ww, h=wh, sill=wz0, center=(c.x - n.x * 0.05, c.y - n.y * 0.05, wz0 + wh / 2), normal=(n.x, n.y), yaw=ang))
    # back wall
    board_wall(rng, C, D, top, base, vertical=rng.random() < 0.35)
    rounded(ns.box("back_cap", (6 * hx, 0.12, 0.07), (0, hy + 0.04, top + 0.02), beam), 0.012)
    board_wall(rng, (3 * hx, hy + 1.3), (-3 * hx, hy + 1.3), 3.0, tint(rng, base))          # the stall behind
    bedding.build(rng, "chopped", 3 * hx, 0.6, density=0.08, cy=hy + 0.7)
    for x in np.linspace(-hx + 0.05, hx - 0.05, rng.choice([2, 3, 3])): ns.box("strip", (0.045, 0.014, top), (float(x), hy - 0.013, top / 2), iron)
    ns.box("strip", (2 * hx, 0.016, 0.045), (0, hy - 0.014, rng.uniform(1.2, 1.7)), iron)
    for x in (-hx, hx):
        for y, hh in ((-hy, h1 + 0.1), (hy, top + 0.05)): ns.box("corner_post", (0.1, 0.1, hh), (x + math.copysign(0.03, x), y + math.copysign(0.03, y), hh / 2), iron)
    # floors: stall bedding, neighbours, aisle pavers
    bed = st.bedding = OPT.get("bed") or "chopped"; bedding.build(rng, bed, hx, hy, footprints=True)
    for sgn in (-1, 1): bedding.build(rng, bed, hx - 0.05, hy, cx=sgn * (2 * hx + 0.02), density=0.3)
    ns.box("outdoors", (80, 80, 0.1), (0, 0, -0.14), simple("ref_ground", lin((92, 78, 58)), 0.95))
    aw = rng.uniform(3.0, 3.5); yf = -hy - aw
    pavers(rng, -3 * hx, 3 * hx, yf, -hy - 0.1)
    st.neigh = [(bar_side * 2 * hx, 0.0)]
    far = paint(rng, base) if OPT.get("style") in PAINTED + ("block",) else wood(rng, tint(rng, base), 0); hi = 3.4                                      # tall outer walls: no sky gaps behind the neighbours
    board_wall(rng, (-3 * hx, yf), (3 * hx, yf), 3.2, tint(rng, base))
    for sgn in (-1, 1):
        ns.box("run_back", (2 * hx, 0.08, hi), (sgn * 2 * hx, hy + 0.04, hi / 2), far)
        ns.box("run_end", (0.08, 2 * hy + aw + 1.4, hi), (sgn * (3 * hx + 0.04), (1.4 - aw) / 2, hi / 2), far)
        board_wall(rng, (sgn * 2 * hx - hx, -hy), (sgn * 2 * hx + hx, -hy), h1, base)
        rounded(ns.box("nb_beam", (2 * hx, 0.13, 0.08), (sgn * 2 * hx, -hy - 0.035, h1 + 0.03), beam), 0.015)
    # aisle things
    xs = [-hx * 0.65, 0.0, hx * 0.65]; rng.shuffle(xs)
    padcol = rng.choice([(70, 88, 122), (36, 40, 52), (122, 124, 126), (96, 40, 44)])
    for k in range(rng.choice([1, 1, 2])): saddle_pad(rng, xs[0] + k * 0.3, -hy - 0.035, h1 + 0.07 + k * 0.025, tint(rng, padcol, 0.2))
    if rng.random() < 0.85: shelf(rng, xs[1], -hy - 0.09)
    for _ in range(rng.randint(1, 3)):
        bucket(rng, rng.uniform(-2 * hx, 2 * hx), yf + rng.uniform(0.25, 0.5), 0.16, rng.choice([(34, 34, 38), (40, 120, 110), (190, 190, 186)]))
    if rng.random() < 0.8: shelf(rng, rng.uniform(-hx, hx), yf + 0.36)
    px = rng.uniform(-hx, hx); col = simple("ref_lead", lin(rng.choice([(30, 30, 34), (40, 60, 120), (150, 40, 40)])), 0.6)
    tube("lead", [(px + 0.9 * s + 0.1 * math.sin(9 * s), -hy - 0.6 - 0.5 * s * s + 0.08 * math.sin(14 * s), 0.02) for s in np.linspace(0, 1, 40)], 0.012, col)
    st.zone_h = 2.0; st.sx, st.sy = round(2 * hx, 2), round(2 * hy, 2); st.size = max(st.sx, st.sy); st.cam_clear = 0.15; st.n_cams = 0
    st.info = dict(preset=REF_ID, name=st.name, group=st.group, sx=st.sx, sy=st.sy, H=round(H, 2), shape="rect", zone_h=st.zone_h, front_h=round(h1, 2),
                   floor=bed, style=OPT.get("style") or "wood", dirt=dirty, aisle_width=round(aw, 2), neighbours=1, ceiling=None, window=dict(role=st.room["window"]["wall"], w=round(ww, 2), h=round(wh, 2), sill=round(wz0, 2)))
    return st
