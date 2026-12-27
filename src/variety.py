"""Scene variety for the NOCTALO-22 generator (0.6): camera mounts and lenses, procedural wall and floor materials, stall interior,
horse variety, lighting. Everything is procedural (Blender shader nodes), no downloaded textures.
Each block is switched on by name in gen.py (--features cams,tex,interior,horses,light); blocks that are off keep the 0.5 behaviour."""
import os, math, random
import bpy
from mathutils import Vector
import nocta_synth as ns

# ---------------------------------------------------------------- 1. cameras
MOUNTS = ("center", "corner", "wall")
LENSES = ("fisheye", "wide")             # equisolid fisheye / ordinary rectilinear wide angle
CCTV_LENS = dict(fov=(95.0, 128.0), barrel=(0.35, 0.85))   # lens "cctv" (2.8-4 mm CCTV lens): horizontal FOV, barrel parameter a of nocta_synth.cctv_lens
ASPECTS = {"4:3": (640, 480), "16:9": (640, 360)}

def camera_pose(rng, size, mount):
    """(position, target, description) of a camera of the given mount type in a stall of the given size (stall walls at +-size/2).
    center: above the middle of the stall, 2.6-3.5 m, looking down with 3-20 degrees of tilt.
    corner: in a corner just under the ceiling, 2.4-3.2 m, looking diagonally down (pitch 30-60 degrees).
    wall:   on a side wall at 2.2-3.5 m, looking across the stall and down."""
    s = size / 2
    if mount == "center":
        z = rng.uniform(2.6, 3.5); p = (rng.uniform(-.3, .3), rng.uniform(-.3, .3), z)
        tilt = math.radians(rng.uniform(3, 20)); a = rng.uniform(0, 2 * math.pi); dz = z - 0.4
        return p, (p[0] + math.tan(tilt) * dz * math.cos(a), p[1] + math.tan(tilt) * dz * math.sin(a), 0.4), "center"
    if mount == "corner":
        sx, sy = rng.choice((-1, 1)), rng.choice((-1, 1)); z = rng.uniform(2.4, 3.2)
        p = (sx * (s - 0.2), sy * (s - 0.2), z)
        return p, (-sx * rng.uniform(0.0, .45) * s, -sy * rng.uniform(0.0, .45) * s, rng.uniform(0.2, 0.9)), "corner"
    side = rng.choice((-1, 1)); along = rng.uniform(-.5, .5) * s; z = rng.uniform(2.2, 3.5)
    tgt = rng.uniform(-.25, .25) * s; h = rng.uniform(0.3, 1.0); d = -side * rng.uniform(0.0, .5) * s
    if rng.random() < 0.5: return (along, side * (s - 0.12), z), (tgt, d, h), "wall"
    return (side * (s - 0.12), along, z), (d, tgt, h), "wall"

def make_cam(sc, rng, size, mount=None, lens=None, aspect=None):
    """Random camera: mount, lens and aspect ratio drawn unless given. Sets the frame size (call before the scene is built:
    ns.reset() uses it, so build_camera_spec() is separate). Returns (cam, spec dict)."""
    spec = camera_spec(rng, mount, lens, aspect)
    ns.set_resolution(*ASPECTS[spec["aspect"]])
    return spec

def camera_spec(rng, mount=None, lens=None, aspect=None):
    mount = mount or rng.choice(MOUNTS); lens = lens or os.environ.get("NOCTA_LENS") or rng.choice(("fisheye", "fisheye", "wide", "wide")); aspect = aspect or rng.choice(("4:3", "16:9"))
    spec = dict(mount=mount, lens=lens, aspect=aspect)
    if lens == "wide": spec["fov"] = round(rng.uniform(90, 120), 1)
    elif lens == "cctv": spec["fov"] = round(rng.uniform(*CCTV_LENS["fov"]), 1); spec["barrel"] = round(rng.uniform(*CCTV_LENS["barrel"]), 3)
    else: spec["f"] = round(rng.uniform(2.0, 3.0), 3)
    return spec

def lens_camera(sc, p, t, spec, roll_deg=0.0):
    """Camera of the spec's lens (fisheye / wide / cctv) at p looking at t."""
    if spec["lens"] == "wide": return ns.make_camera(sc, p, t, model="rectilinear", fov_deg=spec["fov"], roll_deg=roll_deg)
    if spec["lens"] == "cctv":
        spec["tv_distortion_pct"] = ns.cctv_lens(spec["fov"], spec["barrel"], ns.W / ns.H)["tv_distortion_pct"]
        return ns.make_camera(sc, p, t, model="cctv", fov_deg=spec["fov"], barrel=spec["barrel"], roll_deg=roll_deg)
    return ns.make_camera(sc, p, t, lens_mm=spec["f"], model="equisolid", roll_deg=roll_deg)

def build_camera(sc, rng, size, spec):
    p, t, _ = camera_pose(rng, size, spec["mount"])
    return lens_camera(sc, p, t, spec)

# ---------------------------------------------------------------- 2. procedural materials (walls and floors)
# Everything is built from Blender shader nodes (noise, Voronoi, wave, brick textures); no image files, so no licences.
# Texture coordinates are WORLD metres (Geometry > Position), so a pattern has the same scale on every wall and the floor.
def nd(nt, typ, attrs=None, **inp):
    """Create a node, set attributes and inputs (a socket value is linked, anything else is a default value; '_' stands for ' ')."""
    n = nt.nodes.new(typ)
    for k, v in (attrs or {}).items(): setattr(n, k, v)
    for k, v in inp.items():
        sk = n.inputs[k.replace("_", " ")]
        if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, sk)
        else: sk.default_value = v
    return n

def rgb(c, a=1.0): return (c[0], c[1], c[2], a)
def jitter(rng, c, amt=0.15, k=None):
    k = k if k is not None else rng.uniform(1 - amt, 1 + amt)
    return tuple(max(0.0, min(1.0, x * k * rng.uniform(1 - amt / 2, 1 + amt / 2))) for x in c)

def ramp(nt, fac, stops):
    r = nt.nodes.new("ShaderNodeValToRGB"); nt.links.new(fac, r.inputs[0]); e = r.color_ramp
    while len(e.elements) < len(stops): e.elements.new(0.5)
    for el, (p, c) in zip(e.elements, stops): el.position = p; el.color = rgb(c) if len(c) == 3 else c
    return r.outputs[0]

def mixc(nt, fac, a, b, blend='MIX'):
    m = nt.nodes.new("ShaderNodeMixRGB"); m.blend_type = blend
    for i, v in ((0, fac), (1, a), (2, b)):
        if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, m.inputs[i])
        else: m.inputs[i].default_value = v if i == 0 else rgb(v)
    return m.outputs[0]

def math_(nt, op, a, b=None, clamp=False):
    m = nt.nodes.new("ShaderNodeMath"); m.operation = op; m.use_clamp = clamp
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, m.inputs[i])
        else: m.inputs[i].default_value = v
    return m.outputs[0]

def world_coords(nt, kind, rng, scale=(1, 1), rot=0.0):
    """Vector socket of the plane the pattern lives on: kind "floor" -> (x, y); "wallx" (wall running along x) -> (x, z);
    "wally" (wall running along y) -> (y, z). Random offset, so two walls of one stall do not repeat each other."""
    g = nt.nodes.new("ShaderNodeNewGeometry"); sp = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(g.outputs["Position"], sp.inputs[0])
    cm = nt.nodes.new("ShaderNodeCombineXYZ")
    u, v = {"floor": ("X", "Y"), "wallx": ("X", "Z"), "wally": ("Y", "Z")}[kind]
    nt.links.new(sp.outputs[u], cm.inputs[0]); nt.links.new(sp.outputs[v], cm.inputs[1])
    mp = nt.nodes.new("ShaderNodeMapping"); nt.links.new(cm.outputs[0], mp.inputs[0])
    mp.inputs["Location"].default_value = (rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50))
    mp.inputs["Rotation"].default_value = (0, 0, rot); mp.inputs["Scale"].default_value = (scale[0], scale[1], 1.0)
    return mp.outputs[0]

def height(nt):
    """World height (z, metres) as a value socket."""
    g = nt.nodes.new("ShaderNodeNewGeometry"); sp = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(g.outputs["Position"], sp.inputs[0])
    return sp.outputs["Z"]

def noise(nt, co, scale, detail=4.0, rough=0.55, distortion=0.0):
    n = nd(nt, "ShaderNodeTexNoise", Vector=co, Scale=scale, Detail=detail, Roughness=rough, Distortion=distortion); return n.outputs["Fac"]

def voronoi(nt, co, scale, feature="F1", out="Distance", rnd=1.0):
    n = nd(nt, "ShaderNodeTexVoronoi", attrs=dict(feature=feature), Vector=co, Scale=scale, Randomness=rnd); return n.outputs[out]

def smooth(nt, v, lo, hi):
    """0 below lo, 1 above hi (linear), as a value socket."""
    a = math_(nt, 'SUBTRACT', v, lo); return math_(nt, 'MULTIPLY', a, 1.0 / max(hi - lo, 1e-4), clamp=True)

class Mat:
    """A material under construction: nt, the Principled BSDF, and helpers. finish() hooks colour, roughness and bump up."""
    def __init__(self, name):
        self.m = bpy.data.materials.new(name); self.m.use_nodes = True; self.nt = self.m.node_tree
        self.bsdf = self.nt.nodes.get("Principled BSDF"); self.rough = 0.8; self.bump = None
    def finish(self, color, rough=None, bump=None, bump_strength=0.3, metallic=0.0, spec=None):
        nt = self.nt
        nt.links.new(color, self.bsdf.inputs["Base Color"])
        r = rough if rough is not None else self.rough
        if isinstance(r, bpy.types.NodeSocket): nt.links.new(r, self.bsdf.inputs["Roughness"])
        else: self.bsdf.inputs["Roughness"].default_value = r
        self.bsdf.inputs["Metallic"].default_value = metallic
        if bump is not None:
            b = nd(nt, "ShaderNodeBump", Strength=bump_strength, Distance=0.01, Height=bump); nt.links.new(b.outputs[0], self.bsdf.inputs["Normal"])
        if spec is not None:
            for k in ("Specular IOR Level", "Specular"):
                if k in self.bsdf.inputs: self.bsdf.inputs[k].default_value = spec; break
        return self.m

def dirt(M, col, co, rng, kind, amount):
    """Dirt and wear on top of a colour socket: grime near the floor, dark streaks, scuffs and lighter worn patches.
    amount 0..1. For the floor: damp dark patches, manure smears and lighter worn tracks instead of grime near the floor."""
    nt = M.nt
    if kind == "floor":
        patch = smooth(nt, noise(nt, co, rng.uniform(0.6, 1.1), 3, 0.6, 0.4), 0.52 - 0.12 * amount, 0.62)       # damp / soiled patches
        col = mixc(nt, math_(nt, 'MULTIPLY', patch, 0.8 * amount), col, jitter(rng, (0.10, 0.07, 0.04), 0.3), 'MIX')
        worn = smooth(nt, noise(nt, co, rng.uniform(1.5, 2.5), 3, 0.6, 0.3), 0.55, 0.85)
        col = mixc(nt, math_(nt, 'MULTIPLY', worn, 0.12 * amount), col, (0.7, 0.62, 0.45), 'MIX')
        speck = smooth(nt, voronoi(nt, co, rng.uniform(25, 40), "F1", "Distance"), 0.0, 0.25)
        speck = math_(nt, 'SUBTRACT', 1.0, speck)
        col = mixc(nt, math_(nt, 'MULTIPLY', speck, 0.55 * amount), col, (0.07, 0.05, 0.03), 'MIX')            # droppings / dark bits
        M.rough = math_(nt, 'SUBTRACT', getattr(M, 'base_rough', 0.9), math_(nt, 'MULTIPLY', patch, 0.35 * amount)); return col   # damp patches are glossier
    z = height(nt)
    low = math_(nt, 'SUBTRACT', 1.0, smooth(nt, z, 0.0, rng.uniform(0.5, 1.1)))                                   # grime, dark at the floor
    low = math_(nt, 'MULTIPLY', low, noise(nt, co, 4.0, 4, 0.6, 0.5), clamp=True)
    col = mixc(nt, math_(nt, 'MULTIPLY', low, 1.2 * amount, clamp=True), col, jitter(rng, (0.07, 0.05, 0.035), 0.3), 'MIX')
    sx = nd(nt, "ShaderNodeMapping"); nt.links.new(co, sx.inputs[0]); sx.inputs["Scale"].default_value = (rng.uniform(3, 8), 0.5, 1)      # vertical streaks
    streak = smooth(nt, noise(nt, sx.outputs[0], 3.0, 3, 0.6), 0.55, 0.72)
    col = mixc(nt, math_(nt, 'MULTIPLY', streak, 0.45 * amount), col, jitter(rng, (0.05, 0.045, 0.04), 0.3), 'MIX')
    scuff = smooth(nt, noise(nt, co, rng.uniform(2, 4), 2, 0.5, 0.2), 0.55, 0.9)
    col = mixc(nt, math_(nt, 'MULTIPLY', scuff, 0.18 * amount), col, (0.75, 0.72, 0.65), 'MIX')                    # scratched / worn lighter
    return col

# --- walls
def _boards(M, co, rng, width, dark, light, row=30.0, gap=0.004):
    """Vertical boards of one width: (colour, gap mask 1 = board, grain 0..1)."""
    nt = M.nt
    br = nd(nt, "ShaderNodeTexBrick", Vector=co, Color1=rgb(dark), Color2=rgb(light), Mortar=(0.02, 0.015, 0.01, 1), Scale=1.0,
            Mortar_Size=gap / width * 0.5, Mortar_Smooth=0.1, Bias=0.0, Brick_Width=width, Row_Height=row)
    br.inputs["Brick Width"].default_value = width; br.inputs["Row Height"].default_value = row
    sx = nd(nt, "ShaderNodeMapping"); nt.links.new(co, sx.inputs[0]); sx.inputs["Scale"].default_value = (rng.uniform(14, 26), 0.8, 1)
    wv = nd(nt, "ShaderNodeTexWave", attrs=dict(wave_type='BANDS', bands_direction='X'), Vector=sx.outputs[0], Scale=rng.uniform(5, 9),
            Distortion=rng.uniform(5, 10), Detail=3, Detail_Scale=rng.uniform(2, 4), Detail_Roughness=0.6)
    grain = math_(nt, 'ADD', math_(nt, 'MULTIPLY', wv.outputs["Fac"], 0.7), math_(nt, 'MULTIPLY', noise(nt, sx.outputs[0], 8, 4), 0.3))
    return br.outputs["Color"], br.outputs["Fac"], grain

def wall_planks(M, co, rng, weathered=False):
    nt = M.nt; w = rng.uniform(0.12, 0.22)
    if weathered: dark, light = jitter(rng, (0.3, 0.28, 0.25), .2), jitter(rng, (0.55, 0.52, 0.46), .2)
    else: base = rng.choice([(0.34, 0.19, 0.09), (0.45, 0.30, 0.16), (0.22, 0.12, 0.06), (0.52, 0.36, 0.20)]); dark, light = jitter(rng, base, .1, .9), jitter(rng, base, .1, 1.4)
    c, fac, grain = _boards(M, co, rng, w, dark, light)
    col = mixc(nt, math_(nt, 'MULTIPLY', grain, 0.4), c, (0.12, 0.08, 0.05), 'MIX')
    col = mixc(nt, fac, col, (0.015, 0.01, 0.006))
    return col, math_(nt, 'MULTIPLY', grain, math_(nt, 'SUBTRACT', 1.0, fac)), 0.7, 0.35

def wall_plywood(M, co, rng):
    nt = M.nt; base = jitter(rng, (0.55, 0.40, 0.22), .15)
    br = nd(nt, "ShaderNodeTexBrick", Vector=co, Color1=rgb(jitter(rng, base, .1, .85)), Color2=rgb(jitter(rng, base, .1, 1.1)), Mortar=(0.05, 0.035, 0.02, 1),
            Scale=1.0, Mortar_Size=0.004, Mortar_Smooth=0.1, Bias=0.0)
    br.inputs["Brick Width"].default_value = 1.22; br.inputs["Row Height"].default_value = 2.44
    sx = nd(nt, "ShaderNodeMapping"); nt.links.new(co, sx.inputs[0]); sx.inputs["Scale"].default_value = (rng.uniform(0.7, 1.2), 7.0, 1)
    wv = nd(nt, "ShaderNodeTexWave", attrs=dict(wave_type='BANDS', bands_direction='X'), Vector=sx.outputs[0], Scale=rng.uniform(2, 4),
            Distortion=rng.uniform(6, 12), Detail=2, Detail_Scale=3, Detail_Roughness=0.6)
    col = mixc(nt, math_(nt, 'MULTIPLY', wv.outputs["Fac"], 0.55), br.outputs["Color"], mixc(nt, 0.5, br.outputs["Color"], (0.2, 0.12, 0.06)), 'MIX')
    col = mixc(nt, br.outputs["Fac"], col, (0.03, 0.02, 0.01))
    return col, wv.outputs["Fac"], 0.55, 0.15

def wall_concrete(M, co, rng):
    nt = M.nt; g = rng.uniform(0.4, 0.62); base = (g, g * rng.uniform(0.97, 1.02), g * rng.uniform(0.92, 1.0))
    n1 = noise(nt, co, rng.uniform(1.5, 3), 5, 0.6, 0.3); n2 = noise(nt, co, rng.uniform(25, 45), 3, 0.7)
    pores = math_(nt, 'SUBTRACT', 1.0, smooth(nt, voronoi(nt, co, rng.uniform(60, 120), "F1", "Distance"), 0.0, 0.3))
    col = mixc(nt, math_(nt, 'MULTIPLY', n1, 0.7), jitter(rng, base, .1, 0.75), jitter(rng, base, .1, 1.25))
    col = mixc(nt, math_(nt, 'MULTIPLY', n2, 0.25), col, (0.25, 0.25, 0.24), 'MULTIPLY')
    col = mixc(nt, math_(nt, 'MULTIPLY', pores, 0.35), col, (0.15, 0.15, 0.15))
    br = nd(nt, "ShaderNodeTexBrick", Vector=co, Color1=(1, 1, 1, 1), Color2=(1, 1, 1, 1), Mortar=(0, 0, 0, 1), Scale=1.0, Mortar_Size=0.002, Mortar_Smooth=0.2)
    br.inputs["Brick Width"].default_value = 2.4; br.inputs["Row Height"].default_value = 1.2                          # formwork joints
    col = mixc(nt, math_(nt, 'MULTIPLY', br.outputs["Fac"], 0.7), col, (0.08, 0.08, 0.08))
    return col, math_(nt, 'ADD', n2, pores), 0.85, 0.5

def wall_brick(M, co, rng):
    nt = M.nt; base = rng.choice([(0.38, 0.12, 0.07), (0.45, 0.2, 0.12), (0.5, 0.35, 0.22), (0.3, 0.1, 0.06)])
    br = nd(nt, "ShaderNodeTexBrick", Vector=co, Color1=rgb(jitter(rng, base, .1, .8)), Color2=rgb(jitter(rng, base, .1, 1.25)),
            Mortar=rgb(jitter(rng, (0.5, 0.48, 0.44), .1)), Scale=1.0, Mortar_Size=0.012, Mortar_Smooth=0.15, Bias=0.0, Brick_Width=0.22, Row_Height=0.075)
    br.inputs["Brick Width"].default_value = 0.22; br.inputs["Row Height"].default_value = 0.075
    br.inputs["Mortar Size"].default_value = 0.01
    col = mixc(nt, math_(nt, 'MULTIPLY', noise(nt, co, 20, 3), 0.4), br.outputs["Color"], (0.2, 0.15, 0.12), 'MULTIPLY')
    if rng.random() < 0.4:                                                                                     # whitewashed
        wash = smooth(nt, noise(nt, co, 2.5, 4, 0.55, 0.5), 0.5, 0.72); col = mixc(nt, math_(nt, 'MULTIPLY', wash, 0.7), col, (0.85, 0.83, 0.78))
    return col, math_(nt, 'SUBTRACT', 1.0, br.outputs["Fac"]), 0.9, 0.8

def wall_metal(M, co, rng):
    nt = M.nt; painted = rng.random() < 0.5
    base = jitter(rng, rng.choice([(0.12, 0.2, 0.15), (0.45, 0.47, 0.5), (0.5, 0.1, 0.08), (0.12, 0.16, 0.28)]) if painted else (0.5, 0.52, 0.55), .1)
    ridge = nd(nt, "ShaderNodeTexWave", attrs=dict(wave_type='BANDS', bands_direction='X', wave_profile='SIN'), Vector=co, Scale=rng.uniform(9, 14), Distortion=0.0).outputs["Fac"]
    rust = smooth(nt, noise(nt, co, rng.uniform(3, 6), 5, 0.6, 0.5), 0.55 if painted else 0.6, 0.72)
    low = math_(nt, 'SUBTRACT', 1.0, smooth(nt, height(nt), 0.0, 0.9)); rust = math_(nt, 'MULTIPLY', math_(nt, 'ADD', rust, math_(nt, 'MULTIPLY', low, 0.4)), 1.0, clamp=True)
    col = mixc(nt, math_(nt, 'MULTIPLY', ridge, 0.25), base, mixc(nt, 0.5, base, (0, 0, 0)))
    col = mixc(nt, rust, col, jitter(rng, (0.30, 0.12, 0.05), .2))
    rough = math_(nt, 'ADD', 0.35, math_(nt, 'MULTIPLY', rust, 0.5))
    return col, ridge, rough, 0.6

def wall_painted_boards(M, co, rng):
    nt = M.nt; w = rng.uniform(0.12, 0.2); paint = rng.choice([(0.8, 0.78, 0.7), (0.9, 0.9, 0.88), (0.45, 0.65, 0.55), (0.75, 0.6, 0.25), (0.4, 0.5, 0.6), (0.6, 0.25, 0.2)])
    c, fac, grain = _boards(M, co, rng, w, (0.25, 0.15, 0.08), (0.4, 0.28, 0.15))
    p = rng.uniform(0.4, 0.8)
    peel = smooth(nt, noise(nt, co, rng.uniform(4, 8), 5, 0.6, 0.6), p, p + 0.08)
    col = mixc(nt, peel, mixc(nt, math_(nt, 'MULTIPLY', grain, 0.2), jitter(rng, paint, .06), jitter(rng, paint, .06, 0.85)), c)
    col = mixc(nt, fac, col, (0.02, 0.018, 0.015))
    return col, grain, 0.55, 0.3

def wall_plaster(M, co, rng):
    nt = M.nt; paint = rng.choice([(0.85, 0.83, 0.76), (0.92, 0.92, 0.9), (0.7, 0.78, 0.72), (0.8, 0.7, 0.5)])
    base = mixc(nt, math_(nt, 'MULTIPLY', noise(nt, co, rng.uniform(1, 3), 4, 0.5, 0.3), 0.3), jitter(rng, paint, .05), jitter(rng, paint, .05, 0.85))
    chip = smooth(nt, noise(nt, co, rng.uniform(6, 10), 5, 0.65, 0.4), 0.68, 0.76)
    brick = nd(nt, "ShaderNodeTexBrick", Vector=co, Color1=(0.35, 0.14, 0.09, 1), Color2=(0.45, 0.2, 0.12, 1), Mortar=(0.5, 0.48, 0.44, 1), Scale=1.0,
               Mortar_Size=0.01, Mortar_Smooth=0.15)
    brick.inputs["Brick Width"].default_value = 0.22; brick.inputs["Row Height"].default_value = 0.075
    col = mixc(nt, chip, base, brick.outputs["Color"])
    return col, noise(nt, co, 30, 3), 0.9, 0.25

def wall_mixed(M, co, rng):
    """Wood boards below 1.1 m, whitewashed plaster above."""
    nt = M.nt; split = rng.uniform(0.9, 1.2)
    a = wall_planks(M, co, rng); b = wall_plaster(M, co, rng); up = smooth(nt, height(nt), split - 0.01, split + 0.01)
    return mixc(nt, up, a[0], b[0]), a[1], 0.8, 0.3

WALLS = {"planks": lambda M, c, r: wall_planks(M, c, r), "planks_weathered": lambda M, c, r: wall_planks(M, c, r, True),
         "plywood": wall_plywood, "concrete": wall_concrete, "brick": wall_brick, "metal": wall_metal,
         "painted_boards": wall_painted_boards, "plaster": wall_plaster, "wood_and_plaster": wall_mixed}

REAL_SCENE = lambda: os.environ.get("NOCTA_REAL_SCENE") == "1"     # v0.10 realistic stalls (CCTV profile): muted paint, relief bedding, fewer props

def muted(nt, col, rng, lo=0.45, hi=0.8):
    """Real stable paint and wood seen through a cheap camera are far less saturated than our base colours: scale the saturation."""
    h = nt.nodes.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = rng.uniform(lo, hi)
    if isinstance(col, bpy.types.NodeSocket): nt.links.new(col, h.inputs["Color"])
    else: h.inputs["Color"].default_value = rgb(col)
    return h.outputs["Color"]

def wall_material(name, style, axis, rng, dirty=None):
    """Material of one stall wall of the given style; axis "x"/"y" = the direction the wall runs in."""
    M = Mat(name); co = world_coords(M.nt, "wall" + axis, rng); col, bump, rough, bs = WALLS[style](M, co, rng)
    col = dirt(M, col, co, rng, "wall", rng.uniform(0.2, 0.9) if dirty is None else dirty)
    if REAL_SCENE(): col = muted(M.nt, col, rng, *((0.75, 1.0) if style in ("planks", "planks_weathered", "plywood", "brick") else (0.4, 0.7)))
    return M.finish(col, rough=rough, bump=bump, bump_strength=bs, metallic=0.6 if style == "metal" else 0.0, spec=0.3)

# --- floors
def _stems(M, co, rng, n, scale, length, bright, dark, thin):
    """Layers of thin crossed stems (straw, hay): colour socket and a 0..1 coverage socket."""
    nt = M.nt; cov = None; col = rgb(dark)
    for i in range(n):
        mp = nd(nt, "ShaderNodeMapping"); nt.links.new(co, mp.inputs[0])
        mp.inputs["Rotation"].default_value = (0, 0, rng.uniform(0, 3.14)); mp.inputs["Location"].default_value = (rng.uniform(0, 9), rng.uniform(0, 9), 0)
        mp.inputs["Scale"].default_value = (scale / length, scale, 1)
        v = smooth(nt, noise(nt, mp.outputs[0], 1.0, 2, 0.5, 0.15), 0.5 - thin, 0.5 + thin * 0.2)
        shade = jitter(rng, bright, 0.25)
        col = mixc(nt, v, col, shade); cov = v if cov is None else math_(nt, 'MAXIMUM', cov, v)
    return col, cov

def floor_sawdust(M, co, rng):
    nt = M.nt; base = jitter(rng, rng.choice([(0.62, 0.48, 0.3), (0.7, 0.58, 0.38), (0.5, 0.38, 0.22)]), .1)
    fine = noise(nt, co, rng.uniform(70, 110), 3, 0.7); lump = noise(nt, co, rng.uniform(5, 9), 4, 0.6, 0.4)
    chips = smooth(nt, voronoi(nt, co, rng.uniform(40, 60), "F1", "Distance", 1.0), 0.15, 0.4)
    col = mixc(nt, math_(nt, 'MULTIPLY', fine, 0.7), mixc(nt, lump, base, jitter(rng, base, .1, 1.2)), mixc(nt, 0.5, base, (0.1, 0.07, 0.04)), 'MIX')
    col = mixc(nt, math_(nt, 'MULTIPLY', math_(nt, 'SUBTRACT', 1.0, chips), 0.3), col, (0.9, 0.78, 0.55))
    return col, fine, 0.95, 0.4

def floor_straw(M, co, rng):
    nt = M.nt; base = jitter(rng, (0.55, 0.42, 0.2), .1)
    col, cov = _stems(M, co, rng, 5, rng.uniform(14, 22), rng.uniform(4, 7), (0.8, 0.62, 0.28), (0.15, 0.1, 0.05), 0.14)
    col = mixc(nt, math_(nt, 'MULTIPLY', noise(nt, co, 5, 3), 0.5), col, base, 'MULTIPLY')
    return col, cov, 0.85, 0.7

def floor_hay(M, co, rng):
    nt = M.nt
    col, cov = _stems(M, co, rng, 5, rng.uniform(20, 30), rng.uniform(3, 6), (0.52, 0.47, 0.2), (0.12, 0.1, 0.04), 0.13)
    col = mixc(nt, math_(nt, 'MULTIPLY', noise(nt, co, 4, 3), 0.5), col, (1.0, 0.95, 0.85), 'MULTIPLY')
    return col, cov, 0.9, 0.7

def floor_rubber(M, co, rng):
    nt = M.nt; g = rng.uniform(0.04, 0.09); base = (g, g, g * 1.05)
    br = nd(nt, "ShaderNodeTexBrick", Vector=co, Color1=rgb(base), Color2=rgb(jitter(rng, base, .1, 1.4)), Mortar=(0.01, 0.01, 0.01, 1), Scale=1.0,
            Mortar_Size=0.006, Mortar_Smooth=0.1, Bias=0.0)
    br.inputs["Brick Width"].default_value = 1.2; br.inputs["Row Height"].default_value = 1.8
    studs = voronoi(nt, co, rng.uniform(35, 55), "F1", "Distance")
    stud = smooth(nt, studs, 0.0, 0.5); wear = smooth(nt, noise(nt, co, 3, 4, 0.6, 0.5), 0.5, 0.8)
    col = mixc(nt, math_(nt, 'MULTIPLY', wear, 0.25), br.outputs["Color"], (0.2, 0.18, 0.14))                 # dust and bedding on the mats
    col = mixc(nt, br.outputs["Fac"], col, (0.004, 0.004, 0.004))
    return col, math_(nt, 'SUBTRACT', 1.0, stud), 0.65, 0.5

def floor_mixed(M, co, rng):
    """Straw patches over shavings, bare mat showing in places."""
    nt = M.nt; s = floor_sawdust(M, co, rng); t = floor_straw(M, co, rng)
    m = smooth(nt, noise(nt, co, rng.uniform(1.2, 2.2), 3, 0.5, 0.4), 0.45, 0.6)
    return mixc(nt, m, s[0], t[0]), t[1], 0.9, 0.5

def floor_hay_straw(M, co, rng):
    nt = M.nt; s = floor_hay(M, co, rng); t = floor_straw(M, co, rng)
    m = smooth(nt, noise(nt, co, rng.uniform(1.5, 2.5), 3, 0.5, 0.4), 0.45, 0.58)
    return mixc(nt, m, s[0], t[0]), t[1], 0.9, 0.6

def floor_shavings(M, co, rng):
    """Pale wood shavings as in a clean stall: layers of curled flakes (stretched Voronoi cells at random angles), dark gaps between them."""
    nt = M.nt; base = jitter(rng, rng.choice([(0.80, 0.70, 0.52), (0.85, 0.78, 0.62), (0.72, 0.62, 0.45)]), .06)
    col = rgb(jitter(rng, (0.50, 0.40, 0.26), 0.15)); cov = None
    for i in range(4):
        mp = nd(nt, "ShaderNodeMapping"); nt.links.new(co, mp.inputs[0])
        mp.inputs["Rotation"].default_value = (0, 0, rng.uniform(0, 3.14)); mp.inputs["Location"].default_value = (rng.uniform(0, 9), rng.uniform(0, 9), 0)
        sc = rng.uniform(16, 34); mp.inputs["Scale"].default_value = (sc, sc * rng.uniform(0.5, 0.8), 1)
        flake = math_(nt, 'SUBTRACT', 1.0, smooth(nt, voronoi(nt, mp.outputs[0], 1.0, "F1", "Distance", 1.0), 0.25, 0.55))
        col = mixc(nt, flake, col, jitter(rng, base, 0.18, 0.9 + 0.12 * i)); cov = flake if cov is None else math_(nt, 'MAXIMUM', cov, flake)
    mott = noise(nt, co, rng.uniform(2.5, 5), 3, 0.5, 0.3)
    col = mixc(nt, math_(nt, 'MULTIPLY', mott, 0.35), col, (0.95, 0.9, 0.8), 'MULTIPLY')
    return col, cov, 0.9, 0.9

def floor_shavings_hay(M, co, rng):
    nt = M.nt; s = floor_shavings(M, co, rng); h = floor_hay(M, co, rng)
    m = smooth(nt, noise(nt, co, rng.uniform(1.2, 2.2), 3, 0.5, 0.5), 0.5, 0.62)
    return mixc(nt, m, s[0], h[0]), math_(nt, 'MAXIMUM', s[1], math_(nt, 'MULTIPLY', h[1], m)), 0.9, 0.9

FLOORS = {"sawdust": floor_sawdust, "straw": floor_straw, "hay": floor_hay, "rubber_mats": floor_rubber, "straw_shavings": floor_mixed,
          "hay_straw": floor_hay_straw, "shavings": floor_shavings, "shavings_hay": floor_shavings_hay}
FLOOR_W = {"shavings": 3.0, "shavings_hay": 2.5, "sawdust": 1.2, "straw": 1.0, "hay": 0.6, "rubber_mats": 0.8, "straw_shavings": 1.0, "hay_straw": 0.7}

def floor_material(style, rng, dirty=None):
    M = Mat("floor"); co = world_coords(M.nt, "floor", rng); col, bump, rough, bs = FLOORS[style](M, co, rng); M.base_rough = rough
    col = dirt(M, col, co, rng, "floor", rng.uniform(0.2, 1.0) if dirty is None else dirty)
    return M.finish(col, rough=M.rough, bump=bump, bump_strength=bs, spec=0.2)

def stall_materials(rng):
    """Wall style (one for the whole stall, one wall in four has another), floor style, dirt level. Returns (wall_mats, floor_mat, description)."""
    ws = rng.choice(list(WALLS)); fs = rng.choices(list(FLOORS), weights=[FLOOR_W[k] for k in FLOORS])[0]; dirty = rng.uniform(0.15, 1.0); styles = []
    mats = []
    for i, axis in enumerate("xxyy"):
        st = ws if rng.random() > 0.2 else rng.choice(list(WALLS)); styles.append(st)
        mats.append(wall_material(f"wall{i}", st, axis, rng, dirty))
    return mats, floor_material(fs, rng, dirty), dict(wall=ws, walls=styles, floor=fs, dirt=round(dirty, 2))

# ---------------------------------------------------------------- 3. interior: building shell, door, window, fittings, loose objects
import bmesh
from mathutils import Matrix, noise as mnoise

def _obj(name, bm_or_mesh, m, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), smooth=False):
    if isinstance(bm_or_mesh, bmesh.types.BMesh):
        me = bpy.data.meshes.new(name); bm_or_mesh.to_mesh(me); bm_or_mesh.free()
    else: me = bm_or_mesh
    for p in me.polygons: p.use_smooth = smooth
    o = ns.link(bpy.data.objects.new(name, me)); o.data.materials.append(m)
    o.location = loc; o.rotation_euler = rot; o.scale = scale; return o

def cyl(name, r1, r2, h, m, loc, rot=(0, 0, 0), seg=16, caps=True):
    bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=caps, segments=seg, radius1=r1, radius2=r2, depth=h); return _obj(name, bm, m, loc, rot)

def simple(name, color, rough=0.6, metal=0.0, emit=0.0):
    m = ns.mat(name, color, rough, emit); m.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = metal; return m

def hay_material(rng, dry=None):
    """Hay or straw for loose objects: two yellows mixed by noise, stalk-like bump."""
    M = Mat("hay"); nt = M.nt; co = nd(nt, "ShaderNodeTexCoord").outputs["Object"]
    mp = nd(nt, "ShaderNodeMapping"); nt.links.new(co, mp.inputs[0]); mp.inputs["Scale"].default_value = (rng.uniform(25, 40), rng.uniform(25, 40), rng.uniform(4, 8))
    f = noise(nt, mp.outputs[0], 3.0, 4, 0.6, 0.3)
    a = jitter(rng, rng.choice([(0.55, 0.42, 0.18), (0.45, 0.4, 0.15), (0.6, 0.5, 0.25)]), .1); b = jitter(rng, a, .1, 0.55)
    col = mixc(nt, f, b, a)
    return M.finish(col, rough=0.9, bump=f, bump_strength=0.8)

def bucket_shapes():
    return ("pail", "tub", "hanging_pail", "trough")

def make_bucket(kind, loc, rng, wall=None):
    """Bucket-like containers of different shapes: pail (cone, handle), low rubber tub, pail hung on a wall, square wall trough.
    wall: (inward normal, wall point) for the wall-mounted ones. Returns the main object."""
    col = rng.choice([(0.05, 0.1, 0.5), (0.03, 0.03, 0.03), (0.05, 0.3, 0.2), (0.6, 0.1, 0.05), (0.7, 0.7, 0.68), (0.8, 0.55, 0.05)])
    if kind in ("pail", "hanging_pail"):
        m = simple("bucket_m", col, rng.uniform(0.3, 0.6), metal=0.9 if col[0] > .65 and col[1] > .65 else 0.0)
        r1, r2, h = rng.uniform(.10, .14), rng.uniform(.15, .20), rng.uniform(.26, .36)
        bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=False, segments=24, radius1=r1, radius2=r2, depth=h)
        bot = bm.faces.new([bm.verts.new((r1 * math.cos(a), r1 * math.sin(a), -h / 2)) for a in [i * 2 * math.pi / 24 for i in range(24)]])
        o = _obj("bucket", bm, m, loc); sol = o.modifiers.new("s", 'SOLIDIFY'); sol.thickness = 0.008; sol.offset = -1
        hm = simple("handle_m", (0.5, 0.5, 0.5), 0.4, 0.9); bmh = bmesh.new()                    # bail: a thin ring lying across the rim
        bmesh.ops.create_circle(bmh, cap_ends=True, segments=24, radius=r2 * 0.95)
        hd = _obj("handle", bmh, hm, (loc[0], loc[1], loc[2] + h / 2), (math.radians(90), 0, rng.uniform(0, 3.14))); hd.modifiers.new("w", 'WIREFRAME').thickness = 0.008
        hd.scale = (1, 1, 0.5)
        return o
    if kind == "tub":
        m = simple("tub_m", rng.choice([(0.02, 0.02, 0.02), (0.3, 0.05, 0.05), (0.1, 0.1, 0.12), (0.5, 0.4, 0.1)]), 0.75)
        r1, r2, h = rng.uniform(.20, .26), rng.uniform(.28, .36), rng.uniform(.14, .2)
        bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=False, segments=28, radius1=r1, radius2=r2, depth=h)
        bm.faces.new([bm.verts.new((r1 * math.cos(a), r1 * math.sin(a), -h / 2)) for a in [i * 2 * math.pi / 28 for i in range(28)]])
        o = _obj("tub", bm, m, loc); sol = o.modifiers.new("s", 'SOLIDIFY'); sol.thickness = 0.012; sol.offset = -1; return o
    n, p = wall; yaw = math.atan2(-n[0], n[1])                                                           # wall trough: open box on the wall
    m = simple("trough_m", rng.choice([(0.55, 0.55, 0.55), (0.1, 0.3, 0.12), (0.3, 0.3, 0.32)]), 0.5, metal=0.5)
    w_, d_, h_ = rng.uniform(.5, .8), rng.uniform(.25, .35), rng.uniform(.2, .3)
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); bmesh.ops.scale(bm, vec=(w_, d_, h_), verts=bm.verts)
    top = [f for f in bm.faces if f.normal.z > 0.9]; bmesh.ops.delete(bm, geom=top, context='FACES')
    o = _obj("trough", bm, m, loc, (0, 0, yaw)); sol = o.modifiers.new("s", 'SOLIDIFY'); sol.thickness = 0.015; sol.offset = -1; return o

def make_net_hay(loc, rng, wall_normal):
    """A hay net hung on the wall: a lumpy bag of hay inside a net of rope."""
    r = rng.uniform(0.18, 0.26); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=3, radius=r)
    off = rng.uniform(0, 100)
    for v in bm.verts:
        n = mnoise.noise(v.co * 6 + Vector((off, 0, 0))); v.co *= 1 + 0.16 * n; v.co.z *= 1.35
    o = _obj("hay_net_hay", bm, hay_material(rng), loc, smooth=True)
    bm2 = bmesh.new(); bmesh.ops.create_icosphere(bm2, subdivisions=2, radius=r * 1.12)
    for v in bm2.verts: v.co.z *= 1.35
    rope = _obj("hay_net", bm2, simple("rope_m", rng.choice([(0.5, 0.4, 0.2), (0.1, 0.25, 0.1), (0.02, 0.02, 0.02), (0.6, 0.1, 0.05)]), 0.9), loc)
    wf = rope.modifiers.new("net", 'WIREFRAME'); wf.thickness = 0.008; wf.use_even_offset = True
    cyl("hay_net_cord", 0.006, 0.006, 0.5, simple("cord_m", (0.1, 0.1, 0.08), 0.9), (loc[0] - wall_normal[0] * (r * .8), loc[1] - wall_normal[1] * (r * .8), loc[2] + r * 1.35 + .1), seg=6)

def make_hay_pile(loc, rng, r=None):
    r = r or rng.uniform(0.3, 0.55); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=3, radius=r); off = rng.uniform(0, 100)
    for v in bm.verts:
        n = mnoise.noise(v.co * 5 + Vector((off, off, 0))); v.co *= 1 + 0.25 * n; v.co.z = max(v.co.z, -0.02) * rng.uniform(.5, .8)
    return _obj("hay_pile", bm, hay_material(rng), (loc[0], loc[1], 0.0), (0, 0, rng.uniform(0, 6.28)), (rng.uniform(1, 1.4), 1, 1), smooth=True)

def make_manure(loc, rng):
    """A few horse droppings (balls, a little flattened) lying close together, or one spread heap."""
    m = simple("manure_m", rng.choice([(0.05, 0.03, 0.015), (0.09, 0.06, 0.02), (0.07, 0.07, 0.025)]), 0.85)
    for i in range(rng.choice([1, 3, 4, 5, 6])):
        r = rng.uniform(0.025, 0.04); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r); off = rng.uniform(0, 100)
        for v in bm.verts: v.co *= 1 + 0.2 * mnoise.noise(v.co * 30 + Vector((off, 0, 0)))
        _obj("manure", bm, m, (loc[0] + rng.gauss(0, .05), loc[1] + rng.gauss(0, .05), r * .6), scale=(1.1, 1, 0.7), smooth=True)

def make_blanket(loc, yaw, rng):
    """A horse rug hung on the wall (a folded cloth with creases and stripes)."""
    w, h = rng.uniform(0.9, 1.3), rng.uniform(0.6, 0.9); nx, ny = 24, 16
    bm = bmesh.new(); g = bmesh.ops.create_grid(bm, x_segments=nx, y_segments=ny, size=0.5)
    ph = rng.uniform(0, 6); k = rng.uniform(8, 14)
    mx = max(abs(v.co.x) for v in bm.verts); my = max(abs(v.co.y) for v in bm.verts)
    for v in bm.verts:
        x, y = v.co.x / mx * w / 2, v.co.y / my * h / 2; v.co = Vector((x, 0.01 * math.sin(k * x + ph) + 0.015 * mnoise.noise(Vector((x * 3, y * 3, ph))) + 0.02 * (1 - (y / h + .5)), y))
    M = Mat("blanket"); nt = M.nt; co = nd(nt, "ShaderNodeTexCoord").outputs["Object"]
    c1 = rng.choice([(0.35, 0.03, 0.10), (0.03, 0.08, 0.30), (0.05, 0.25, 0.12), (0.10, 0.10, 0.10), (0.5, 0.35, 0.1)]); c2 = jitter(rng, rng.choice([(0.8, 0.8, 0.75), (0.5, 0.45, 0.1), (0.05, 0.05, 0.05)]), .1)
    sx = nd(nt, "ShaderNodeMapping"); nt.links.new(co, sx.inputs[0]); sx.inputs["Scale"].default_value = (1, 1, 1)
    st = nd(nt, "ShaderNodeTexWave", attrs=dict(wave_type='BANDS', bands_direction='X', wave_profile='SAW'), Vector=sx.outputs[0], Scale=rng.uniform(5, 12), Distortion=0.0)
    band = smooth(nt, st.outputs["Fac"], 0.8, 0.85); weave = noise(nt, co, 150, 1, 0.5)
    col = mixc(nt, band, jitter(rng, c1, .1), c2); col = mixc(nt, math_(nt, 'MULTIPLY', weave, 0.3), col, (0, 0, 0))
    mt = M.finish(col, rough=0.95, bump=weave, bump_strength=0.3)
    o = _obj("blanket", bm, mt, loc, (0, 0, yaw)); sol = o.modifiers.new("s", 'SOLIDIFY'); sol.thickness = 0.015
    return o

def make_halter(loc, yaw, rng):
    """Halter on a hook: noseband ring, crown loop, cheek straps, lead rope hanging down."""
    col = rng.choice([(0.6, 0.05, 0.05), (0.03, 0.1, 0.5), (0.03, 0.4, 0.15), (0.02, 0.02, 0.02), (0.25, 0.12, 0.05), (0.8, 0.5, 0.05)])
    m = simple("halter_m", col, 0.7); rope = simple("lead_m", jitter(rng, rng.choice([(0.7, 0.7, 0.65), col, (0.05, 0.05, 0.05)]), .1), 0.9)
    R = Matrix.Rotation(yaw, 4, 'Z'); P = Vector(loc)
    def put(o, off, rot=(0, 0, 0)): o.location = P + (R.to_3x3() @ Vector(off)); o.rotation_euler = (Matrix.Rotation(yaw, 3, 'Z') @ Euler_(rot).to_matrix()).to_euler(); return o
    def torus(name, R_, r_, mm):
        bm = bmesh.new(); bmesh.ops.create_circle(bm, cap_ends=True, segments=24, radius=R_); o = _obj(name, bm, mm)
        wf = o.modifiers.new("w", 'WIREFRAME'); wf.thickness = r_ * 2; wf.use_even_offset = False; return o
    put(torus("halter_nose", 0.11, 0.012, m), (0, 0.05, -0.17), (math.radians(80), 0, 0))
    put(torus("halter_crown", 0.15, 0.012, m), (0, 0.04, -0.02), (math.radians(100), 0, 0))
    for sx in (-1, 1): put(cyl("halter_cheek", 0.011, 0.011, 0.2, m, (0, 0, 0), seg=6), (sx * 0.11, 0.05, -0.1), (0, math.radians(sx * 8), 0))
    put(cyl("halter_rope", 0.008, 0.008, rng.uniform(0.6, 1.0), rope, (0, 0, 0), seg=6), (0.0, 0.07, -0.55))
    put(cyl("hook", 0.01, 0.01, 0.07, simple("hook_m", (0.4, 0.4, 0.4), 0.4, 0.9), (0, 0, 0), (math.pi / 2, 0, 0), seg=8), (0, 0.035, 0.12))

def Euler_(r):
    from mathutils import Euler; return Euler(r)

def make_waterer(loc, yaw, rng):
    """Automatic drinker on the wall: bowl (half sphere), body, paddle, supply pipe going up."""
    R3 = Matrix.Rotation(yaw, 3, 'Z'); P = Vector(loc)
    body = rng.choice([(0.02, 0.2, 0.5), (0.45, 0.47, 0.5), (0.02, 0.02, 0.02), (0.6, 0.6, 0.55)]); mb = simple("drinker_m", body, 0.4, metal=0.9 if body[0] > .4 else 0.0)
    mm = simple("bowl_m", (0.55, 0.57, 0.6), 0.25, 0.95)
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=0.14)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0), plane_no=(0, 0, 1), clear_outer=True)
    o = _obj("bowl", bm, mm, P + R3 @ Vector((0, 0.15, 0)), (0, 0, yaw)); sol = o.modifiers.new("s", 'SOLIDIFY'); sol.thickness = 0.006
    bx = bmesh.new(); bmesh.ops.create_cube(bx, size=1.0); bmesh.ops.scale(bx, vec=(0.22, 0.12, 0.16), verts=bx.verts)
    _obj("drinker_body", bx, mb, P + R3 @ Vector((0, 0.07, 0.12)), (0, 0, yaw))
    bp = bmesh.new(); bmesh.ops.create_cube(bp, size=1.0); bmesh.ops.scale(bp, vec=(0.05, 0.012, 0.07), verts=bp.verts)
    _obj("paddle", bp, mm, P + R3 @ Vector((0, 0.1, 0.04)), (0.3, 0, yaw))
    cyl("pipe", 0.014, 0.014, 3.0, simple("pipe_m", (0.35, 0.35, 0.37), 0.5, 0.9), P + R3 @ Vector((0, 0.03, 1.6)), seg=10)

def window_frame_and_bars(cx, cy, cz, w, h, normal, yaw, rng):
    fm = simple("frame_m", rng.choice([(0.05, 0.05, 0.05), (0.8, 0.8, 0.8), (0.3, 0.15, 0.07)]), 0.6); t = 0.07
    R3 = Matrix.Rotation(yaw, 3, 'Z'); C = Vector((cx, cy, cz))
    for off, sz in (((0, 0, h / 2), (w + 2 * t, 0.12, t)), ((0, 0, -h / 2), (w + 2 * t, 0.12, t)), ((w / 2, 0, 0), (t, 0.12, h)), ((-w / 2, 0, 0), (t, 0.12, h))):
        o = ns.box("win_frame", sz, C + R3 @ Vector(off), fm); o.rotation_euler = (0, 0, yaw)
    if rng.random() < 0.7:                                                                      # mullions and a transom
        nm = rng.choice([1, 2, 3])
        for k in range(nm):
            o = ns.box("win_mullion", (0.03, 0.05, h), C + R3 @ Vector((-w / 2 + w * (k + 1) / (nm + 1), 0, 0)), fm); o.rotation_euler = (0, 0, yaw)
        o = ns.box("win_transom", (w, 0.05, 0.03), C, fm); o.rotation_euler = (0, 0, yaw)

def neighbours(size, rng, dirty):
    """Neighbouring stalls (same size) behind some of the four walls, as in a row of boxes: bedding of their own, a far partition and
    side partitions, each a wooden lower part with a grille (sometimes solid). Returns the list of sides."""
    s = size / 2; sides = []; st = rng.choice(["planks", "planks_weathered", "painted_boards", "plywood"]); bm_ = ns.bar_material(rng)
    wx, wy = wall_material("nbx", st, "x", rng, dirty), wall_material("nby", st, "y", rng, dirty); grille = rng.random() < 0.8; h = rng.uniform(0.85, 1.1)
    for n in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        if rng.random() > 0.7: continue
        sides.append(n); C = (n[0] * size, n[1] * size)
        ns.box("nb_floor", (size, size, 0.1), (C[0], C[1], -0.05 + 0.003), floor_material(rng.choices(list(FLOORS), weights=[FLOOR_W[k] for k in FLOORS])[0], rng, dirty))
        t = (abs(n[1]), abs(n[0]))                                                   # unit vector across the neighbour
        lines = [((n[0] * 3 * s, n[1] * 3 * s), t, -s, s)] + [((C[0] + t[0] * k * s, C[1] + t[1] * k * s), n, -s, s) for k in (-1, 1)]
        for (cx, cy), d, t0, t1 in lines:                                            # (centre, direction along the partition)
            ax = "x" if d[0] != 0 else "y"; m = wx if ax == "x" else wy
            ns.box("nb_wall", (size if ax == "x" else .06, .06 if ax == "x" else size, ns.WALL_H), (cx, cy, ns.WALL_H / 2), m)
            if grille: ns.bar_panel(ax, cy if ax == "x" else cx, (cx if ax == "x" else cy) - s, (cx if ax == "x" else cy) + s, ns.WALL_H, h, bm_, 0.09, 0.012)
    return sides

def build_room(sc, rng, size, ceiling, dirty):
    """Building around the stall: four outer walls with a window in one, a floor beyond the stall, optionally a ceiling.
    Returns a dict (window centre, normal, ceiling height, ...) used by the lighting."""
    s = size / 2; R = 1.5 * size + 1.0; Hr = rng.uniform(3.8, 4.8); T = 0.25
    st = rng.choice(["concrete", "brick", "plaster", "metal", "painted_boards", "planks"])
    ai = Mat("aisle"); co = world_coords(ai.nt, "floor", rng); col, bump, rough, bs = wall_concrete(ai, co, rng)
    ns.box("aisle", (2 * R + 2, 2 * R + 2, 0.1), (0, 0, -0.07), ai.finish(dirt(ai, col, co, rng, "floor", 0.5), rough=0.85, bump=bump, bump_strength=bs))
    wk = rng.choice(range(4)); n = [(0, -1), (0, 1), (-1, 0), (1, 0)][wk]                   # window wall (same numbering as the stall walls)
    w, h = rng.uniform(1.0, 1.8), rng.uniform(0.8, 1.3); sill = rng.uniform(1.7, 2.6); along = rng.uniform(-0.45, 0.45) * R
    nbs = neighbours(size, rng, dirty) if rng.random() < 0.85 else []
    info = dict(neighbours=len(nbs), style=st, room=R, height=Hr, window=dict(wall=wk, w=round(w, 2), h=round(h, 2), sill=round(sill, 2)), ceiling=ceiling)
    for i, (x, y, ax) in enumerate([(0, R, "x"), (0, -R, "x"), (R, 0, "y"), (-R, 0, "y")]):
        m = wall_material(f"room{i}", st, ax, rng, dirty); L = 2 * R + T
        if i != wk: ns.box(f"room{i}", (L, T, Hr) if ax == "x" else (T, L, Hr), (x, y, Hr / 2), m); continue
        t_ = Vector((1, 0)) if ax == "x" else Vector((0, 1)); c = Vector((x, y)) + t_ * along; zc = sill + h / 2    # wall with a hole
        def piece(a0, a1, z0, z1):
            if a1 - a0 < 1e-3 or z1 - z0 < 1e-3: return
            p = Vector((x, y)) + t_ * (a0 + a1) / 2; ns.box(f"room{i}_p", ((a1 - a0), T, z1 - z0) if ax == "x" else (T, (a1 - a0), z1 - z0), (p.x, p.y, (z0 + z1) / 2), m)
        piece(-R - T / 2, along - w / 2, 0, Hr); piece(along + w / 2, R + T / 2, 0, Hr); piece(along - w / 2, along + w / 2, 0, sill); piece(along - w / 2, along + w / 2, sill + h, Hr)
        info["window"].update(center=(c.x, c.y, zc), normal=n, yaw=math.atan2(-n[0], n[1]))
        window_frame_and_bars(c.x, c.y, zc, w, h, n, math.atan2(-n[0], n[1]), rng)
    if ceiling: ns.box("ceiling", (2 * R + 2 * T, 2 * R + 2 * T, 0.15), (0, 0, Hr + 0.075), wall_material("ceiling", rng.choice(["plaster", "planks_weathered", "metal"]), "x", rng, dirty))
    return info

def make_door(side, size, rng, kind, wall_h=ns.WALL_H):
    """Stall door hung on the inside of the wall `side` (stall-wall index): kind "solid" (planked leaf) or "grille" (solid lower
    part, bars above). A sliding-door look: leaf, frame, top rail and a handle. Returns a short description."""
    s = size / 2; n = [(0, -1), (0, 1), (-1, 0), (1, 0)][side]; yaw = math.atan2(-n[0], n[1])
    wd = rng.uniform(1.1, 1.4); top = rng.uniform(1.8, 2.05); z0 = 0.05; off = 0.03 + 0.03
    centre = Vector((-n[0] * (s - off), -n[1] * (s - off))); t = Vector((abs(n[1]), abs(n[0]))); along = rng.uniform(-.25, .25) * (size - wd)
    R3 = Matrix.Rotation(yaw, 3, 'Z'); C = Vector((centre.x + t.x * along, centre.y + t.y * along, 0))
    wood = wall_material("door_wood", rng.choice(["planks", "planks_weathered", "painted_boards"]), "x" if side < 2 else "y", rng, rng.uniform(0.2, 0.7))
    frame = simple("door_frame", rng.choice([(0.05, 0.05, 0.05), (0.25, 0.12, 0.05), (0.15, 0.2, 0.12), (0.45, 0.3, 0.15)]), 0.6)
    metal = simple("door_metal", (0.45, 0.45, 0.47), 0.4, 0.9)
    def part(name, dims, c, m):
        o = ns.box(name, dims, C + R3 @ Vector(c), m); o.rotation_euler = (0, 0, yaw); return o
    low_top = wall_h if kind == "grille" else top
    part("door_leaf", (wd, 0.04, low_top - z0), (0, 0, (low_top + z0) / 2), wood)
    for sx in (-1, 1): part("door_post", (0.07, 0.07, top - z0), (sx * wd / 2, 0, (top + z0) / 2), frame)
    part("door_top", (wd + .07, 0.07, 0.07), (0, 0, top), frame)
    part("door_mid", (wd, 0.06, 0.06), (0, 0, low_top), frame)
    if kind == "grille":
        nb = int(wd / 0.09)
        for k in range(nb):
            o = cyl("door_bar", 0.011, 0.011, top - low_top, metal, C + R3 @ Vector((-wd / 2 + (k + 0.5) * wd / nb, 0, (top + low_top) / 2)), seg=6)
    part("door_rail", (wd * 1.8, 0.03, 0.05), (wd * 0.4, -0.06 * 0, top + 0.12), metal)
    part("door_handle", (0.04, 0.05, 0.22), (wd / 2 - 0.12, 0.05, 0.95), metal)
    part("door_latch", (0.2, 0.03, 0.03), (wd / 2 - 0.15, 0.04, 0.78), metal)
    return dict(kind=kind, side=side, width=round(wd, 2))

def free_spot(rng, s, avoid, margin, r, tries=40):
    """A random floor point at least `margin` from the walls and r from every (x, y, radius) in avoid; None if none is found."""
    for _ in range(tries):
        p = (rng.uniform(-s + margin, s - margin), rng.uniform(-s + margin, s - margin))
        if all(math.hypot(p[0] - ax, p[1] - ay) > ar + r for ax, ay, ar in avoid): return p
    return None

def populate(sc, rng, size, avoid, rooms=True, ceiling=False, objs=None):
    """Stall fittings and loose objects, each present with its own probability: door (solid or grille), automatic drinker, hay net,
    hay pile, droppings, rug on the wall, halter, buckets of different shapes. `avoid`: [(x, y, r)] floor areas to keep clear
    (the horse). Returns a dict of what was added."""
    s = size / 2; d = {}; dirty = rng.uniform(0.2, 0.9)
    if rooms: d["room"] = build_room(sc, rng, size, ceiling, dirty)
    wl = lambda i, along, off=0.0: (lambda n, t: (-n[0] * (s - 0.03 - off) + t[0] * along, -n[1] * (s - 0.03 - off) + t[1] * along))(
        [(0, -1), (0, 1), (-1, 0), (1, 0)][i], [(1, 0), (1, 0), (0, 1), (0, 1)][i])
    nw = lambda i: [(0, -1), (0, 1), (-1, 0), (1, 0)][i]; yawof = lambda i: math.atan2(-nw(i)[0], nw(i)[1])
    door_side = rng.randrange(4); d["door"] = make_door(door_side, size, rng, rng.choice(["solid", "grille"])) if rng.random() < 0.85 else None
    others = [i for i in range(4) if i != door_side]; used = {}
    def wall_slot(width):                                       # free stretch of a non-door wall
        for _ in range(20):
            i = rng.choice(others); a = rng.uniform(-s + width / 2 + .25, s - width / 2 - .25)
            if all(abs(a - b) > (width + w2) / 2 + .1 for b, w2 in used.get(i, [])): used.setdefault(i, []).append((a, width)); return i, a
        return None
    if rng.random() < 0.55 and (sl := wall_slot(0.5)):
        i, a = sl; p = wl(i, a, 0.08); make_waterer((p[0], p[1], rng.uniform(.65, .95)), yawof(i), rng); d["waterer"] = True
    if rng.random() < 0.55 and (sl := wall_slot(0.6)):
        i, a = sl; n = nw(i); p = wl(i, a, 0.22); make_net_hay((p[0], p[1], rng.uniform(1.2, 1.7)), rng, n); d["hay_net"] = True
    if rng.random() < 0.35 and (sl := wall_slot(1.2)):
        i, a = sl; p = wl(i, a, 0.0); make_blanket((p[0], p[1], rng.uniform(1.0, 1.3)), yawof(i), rng); d["wall_rug"] = True
    if rng.random() < 0.4 and (sl := wall_slot(0.4)):
        i, a = sl; p = wl(i, a, 0.0); make_halter((p[0], p[1], rng.uniform(1.4, 1.75)), yawof(i), rng); d["halter"] = True
    if rng.random() < 0.5 and (sl := wall_slot(0.9)):
        i, a = sl; p = wl(i, a, 0.18); make_bucket("trough", (p[0], p[1], rng.uniform(0.7, 1.0)), rng, wall=(nw(i), p)); d["buckets"] = d.get("buckets", []) + ["trough"]
    if rng.random() < 0.3 and (sl := wall_slot(0.4)):
        i, a = sl; p = wl(i, a, 0.18); make_bucket("hanging_pail", (p[0], p[1], rng.uniform(0.8, 1.2)), rng); d["buckets"] = d.get("buckets", []) + ["hanging_pail"]
    for kind in ("pail", "tub"):                                # floor buckets
        if rng.random() < (0.5 if kind == "pail" else 0.35) and (p := free_spot(rng, s, avoid, 0.4, 0.4)):
            make_bucket(kind, (p[0], p[1], 0.14 if kind == "pail" else 0.09), rng); d["buckets"] = d.get("buckets", []) + [kind]
    if rng.random() < 0.5 and (p := free_spot(rng, s, avoid, 0.5, 0.6)): make_hay_pile(p, rng); d["hay_pile"] = True
    for _ in range(rng.choice([0, 0, 1, 2, 3])):
        if (p := free_spot(rng, s, avoid, 0.3, 0.45)): make_manure(p, rng); d["manure"] = d.get("manure", 0) + 1
    return d

# ---------------------------------------------------------------- 4. horses: build, coat, markings, hair, rugs
# assets/ holds ONE horse model (horse-rigged.blend), so the variety comes from this block: proportions, coat colours and patterns,
# white markings on the face and legs, mane and tail length, rugs of different cut, colour and pattern.
COATS_EXT = {  # name: (coat, mane and tail, hooves)
    "dun": ((0.42, 0.30, 0.16), (0.04, 0.03, 0.02), (0.10, 0.08, 0.05)),
    "buckskin": ((0.48, 0.30, 0.10), (0.03, 0.03, 0.03), (0.06, 0.05, 0.04)),
    "liver_chestnut": ((0.12, 0.05, 0.03), (0.10, 0.05, 0.03), (0.10, 0.07, 0.05)),
    "cremello": ((0.78, 0.66, 0.46), (0.90, 0.86, 0.76), (0.40, 0.33, 0.25)),
    "dark_grey": ((0.30, 0.30, 0.31), (0.45, 0.45, 0.46), (0.15, 0.15, 0.15)),
    "flaxen_chestnut": ((0.38, 0.17, 0.07), (0.80, 0.70, 0.50), (0.25, 0.20, 0.14)),
}
BUILDS = {  # name: (scale range, (width, length, height) factors, weight): pony, light, warmblood, draught
    "pony": ((0.78, 0.88), (1.05, 0.95, 0.92), 0.15), "light": ((0.94, 1.04), (0.93, 1.0, 1.04), 0.3),
    "warmblood": ((1.0, 1.1), (1.05, 1.0, 1.0), 0.35), "draught": ((1.06, 1.16), (1.2, 1.04, 1.03), 0.2)}
MARKS_FACE = ("none", "none", "star", "strip", "blaze", "star_strip", "snip", "bald")
MARKS_LEG = ("none", "sock", "half", "stocking")
LEG_Z = {"sock": 0.24, "half": 0.38, "stocking": 0.62}      # rig units (the horse is ~2.4 tall): white up to this height

def horse_look(rng, **force):
    """Random look of one horse: build, coat, pattern, white markings, hooves, hair, rug (or None). Described fully in the dict.
    Coat, pattern, markings and hair come from coats.sample(); force=... (coat=, pattern=, face=, legs=) pins some of them."""
    import coats
    b = rng.choices(list(BUILDS), weights=[v[2] for v in BUILDS.values()])[0]; (lo, hi), an, _w = BUILDS[b]
    look = dict(build=b, scale=round(rng.uniform(lo, hi), 3), aniso=tuple(round(a * rng.uniform(.97, 1.03), 3) for a in an), rug=None)
    if os.environ.get("NOCTA_PLAIN_COAT") == "1": force = dict(force, pattern="none")   # v0.12: natural solid coats only (white markings stay)
    look.update(coats.sample(rng, **force))
    if rng.random() < float(os.environ.get("NOCTA_RUG_P", "0.3")):                   # v0.12 sets 0: no rugs (they looked artificial)
        part = rng.choice(["full", "full", "neck", "quarter", "back"])
        look["rug"] = dict(color=rng.choice([(0.35, 0.03, 0.10), (0.03, 0.08, 0.30), (0.05, 0.25, 0.12), (0.10, 0.10, 0.10), (0.5, 0.35, 0.1), (0.45, 0.45, 0.45), (0.5, 0.1, 0.02)]),
                           color2=rng.choice([(0.8, 0.8, 0.75), (0.05, 0.05, 0.05), (0.7, 0.5, 0.05), (0.6, 0.05, 0.05)]), pattern=rng.choice(["solid", "solid", "trim", "stripes", "plaid"]),
                           part=part, bottom={"full": rng.uniform(0.85, 1.1), "neck": rng.uniform(0.85, 1.05), "quarter": 1.0, "back": 1.3}[part],
                           neck=part == "neck", y0=0.05 if part == "quarter" else None)
    return look

def _rest_coords(nt, me):
    """Value sockets (x, y, z) of the shading point in the RIG's rest pose (metres in rig units): Generated coordinates are normalised
    to the bounding box of the undeformed mesh, so a marking drawn in these coordinates stays on the skin in every pose."""
    v = [vv.co for vv in me.data.vertices]; mn = Vector((min(p.x for p in v), min(p.y for p in v), min(p.z for p in v))); mx = Vector((max(p.x for p in v), max(p.y for p in v), max(p.z for p in v)))
    tc = nd(nt, "ShaderNodeTexCoord"); mp = nd(nt, "ShaderNodeMapping"); nt.links.new(tc.outputs["Generated"], mp.inputs[0])
    mp.inputs["Scale"].default_value = tuple(mx - mn); mp.inputs["Location"].default_value = tuple(mn)
    sp = nd(nt, "ShaderNodeSeparateXYZ"); nt.links.new(mp.outputs[0], sp.inputs[0]); return sp.outputs["X"], sp.outputs["Y"], sp.outputs["Z"], mp.outputs[0]

def _band(nt, v, lo, hi, soft):
    """1 where lo < v < hi, soft edges."""
    return math_(nt, 'MULTIPLY', smooth(nt, v, lo - soft, lo), math_(nt, 'SUBTRACT', 1.0, smooth(nt, v, hi, hi + soft)))

def apply_look(me, rig, name, coat, look):
    """Coat colour and pattern, markings, hooves, mane and tail of a loaded rigged horse (coats.py). Build is applied by the pose code."""
    import coats; coats.apply(me, rig, name, look)

def rug_material(name, rug):
    """Rug of a given colour and pattern: solid, trim (contrasting border at the lower edge), stripes, plaid. Pattern in rig coordinates."""
    M = Mat(name + "_rugm"); nt = M.nt; c1, c2 = rug["color"], rug["color2"]
    tc = nd(nt, "ShaderNodeTexCoord"); sp = nd(nt, "ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Object"], sp.inputs[0])
    base = mixc(nt, 0.0, c1, c1)
    if rug["pattern"] == "stripes":
        w = nd(nt, "ShaderNodeTexWave", attrs=dict(wave_type='BANDS', bands_direction='X', wave_profile='SAW'), Vector=tc.outputs["Object"], Scale=6.0)
        base = mixc(nt, smooth(nt, w.outputs["Fac"], 0.75, 0.8), c1, c2)
    elif rug["pattern"] == "plaid":
        a = nd(nt, "ShaderNodeTexWave", attrs=dict(wave_type='BANDS', bands_direction='X', wave_profile='SAW'), Vector=tc.outputs["Object"], Scale=5.0)
        b = nd(nt, "ShaderNodeTexWave", attrs=dict(wave_type='BANDS', bands_direction='Y', wave_profile='SAW'), Vector=tc.outputs["Object"], Scale=5.0)
        m = math_(nt, 'MAXIMUM', smooth(nt, a.outputs["Fac"], 0.78, 0.82), smooth(nt, b.outputs["Fac"], 0.78, 0.82)); base = mixc(nt, math_(nt, 'MULTIPLY', m, 0.8), c1, c2)
    elif rug["pattern"] == "trim":
        base = mixc(nt, smooth(nt, sp.outputs["Z"], rug.get("bottom", 1.0) + 0.1, rug.get("bottom", 1.0) + 0.04), c1, c2)
    weave = noise(nt, tc.outputs["Object"], 160, 1, 0.5)
    base = mixc(nt, math_(nt, 'MULTIPLY', weave, 0.25), base, (0, 0, 0))
    return M.finish(base, rough=0.95, bump=weave, bump_strength=0.3)

# ---------------------------------------------------------------- 5. light: day with and without a window, artificial, dusk, night with IR
LIGHT_MODES = {"day_window": 0.20, "day_diffuse": 0.14, "artificial": 0.22, "dusk": 0.14, "night_ir": 0.30}

def light_mode(rng): return rng.choices(list(LIGHT_MODES), weights=list(LIGHT_MODES.values()))[0]

def _lamp(kind, name, energy, loc, color=(1, 1, 1), rot=None, **kw):
    ld = bpy.data.lights.new(name, kind); ld.energy = energy; ld.color = color
    for k, v in kw.items(): setattr(ld, k, v)
    lo = ns.link(bpy.data.objects.new(name, ld)); lo.location = loc
    if rot is not None: lo.rotation_euler = rot
    return lo

def _aim(d): return Vector(d).normalized().to_track_quat('-Z', 'Y').to_euler()      # lamp whose -Z axis points along d

def _blind(room, rng):
    """Close the window opening with a plain board (day without a window, artificial light, night)."""
    w = room["window"]; c = w["center"]; n = w["normal"]; t = (abs(n[1]), abs(n[0]))
    m = simple("blind", (0.35, 0.35, 0.33), 0.9); o = ns.box("window_board", (w["w"] + 0.15, 0.3, w["h"] + 0.15), (c[0], c[1], c[2]), m)
    o.rotation_euler = (0, 0, w["yaw"])

def setup_light(sc, rng, cam, size, room, mode):
    """Create the lights and the world for one of LIGHT_MODES. room: dict from build_room() (None: no building, only the world is used).
    Returns a description dict for the meta file."""
    s = size / 2; d = dict(mode=mode); H = room["height"] if room else 4.0
    win = room["window"] if room and "center" in room["window"] else None; Wc = Vector(win["center"]) if win else None
    nin = Vector((win["normal"][0], win["normal"][1], 0)) if win else None
    target = Vector((rng.uniform(-.6, .6) * s, rng.uniform(-.6, .6) * s, 0.3))
    def sky_fill(energy, color):                    # soft light coming in through the window (the sun disc alone would leave the rest black)
        if not win: return
        _lamp('AREA', "sky_fill", energy, tuple(Wc - nin * 0.4), color, _aim((nin.x, nin.y, -0.25)), shape='RECTANGLE', size=win["w"] * 1.3, size_y=win["h"] * 1.3)
    if mode == "day_window":
        ns.set_world(sc, (0.55, 0.72, 1.0), rng.uniform(1.0, 2.2))
        if win:
            dr = (target - Wc); dr.x += rng.uniform(-.8, .8); dr.y += rng.uniform(-.8, .8)
            _lamp('SUN', "sun", rng.uniform(3.0, 6.0), (0, 0, 10), (1.0, 0.95, 0.85), _aim(dr), angle=rng.uniform(0.01, 0.05))
            e = rng.uniform(250, 700); sky_fill(e, (0.75, 0.85, 1.0)); d.update(sun_through_window=True, sky_fill_w=round(e))
        else: _lamp('SUN', "sun", rng.uniform(1.5, 3.0), (0, 0, 10), (1, .95, .85), (rng.uniform(.3, .9), 0, rng.uniform(0, 6.28)), angle=0.05)
    elif win and mode != "dusk": _blind(room, rng)
    if mode == "day_diffuse":
        ns.set_world(sc, (0.6, 0.7, 0.9), 0.0 if room else 0.8)
        for _ in range(rng.choice([1, 2, 3])):
            e = rng.uniform(500, 1400); _lamp('AREA', "skylight", e, (rng.uniform(-.5, .5) * s, rng.uniform(-.5, .5) * s, H - 0.1), (0.93, 0.96, 1.0), (0, 0, 0),
                                                shape='SQUARE', size=rng.uniform(1.0, 2.0)); d["skylights_w"] = round(e)
    elif mode == "artificial":
        ns.set_world(sc, (0.5, 0.55, 0.7), 0.0)
        warm = rng.random() < 0.5; d["lamp"] = "bulb" if warm else "fluorescent"
        if warm:
            e = rng.uniform(500, 1600); _lamp('POINT', "bulb", e, (rng.uniform(-.4, .4) * s, rng.uniform(-.4, .4) * s, min(H - 0.3, rng.uniform(2.6, 3.6))), rng.choice([(1.0, 0.72, 0.45), (1.0, 0.82, 0.62)]), shadow_soft_size=0.08); d["w"] = round(e)
        else:
            for _ in range(rng.choice([1, 2])):
                e = rng.uniform(300, 800); lo = _lamp('AREA', "tube", e, (rng.uniform(-.4, .4) * s, rng.uniform(-.4, .4) * s, H - 0.1), rng.choice([(0.85, 0.93, 1.0), (1.0, 1.0, 0.95)]), (0, 0, rng.choice([0, math.pi / 2])),
                                                     shape='RECTANGLE', size=1.2, size_y=0.12); d["w"] = round(e)
    elif mode == "dusk":
        ns.set_world(sc, (0.35, 0.45, 0.75), rng.uniform(0.15, 0.5))
        if win:
            el = math.radians(rng.uniform(3, 10)); az = rng.uniform(-.4, .4)
            dr = Vector((nin.x * math.cos(az) - nin.y * math.sin(az), nin.x * math.sin(az) + nin.y * math.cos(az), 0)) * math.cos(el) + Vector((0, 0, -math.sin(el)))
            _lamp('SUN', "sun", rng.uniform(1.0, 2.5), (0, 0, 10), (1.0, 0.55, 0.3), _aim(dr), angle=0.04); sky_fill(rng.uniform(40, 150), (0.5, 0.6, 1.0)); d["sun_low"] = True
        if rng.random() < 0.5:
            e = rng.uniform(80, 260); _lamp('POINT', "bulb", e, (rng.uniform(-.4, .4) * s, rng.uniform(-.4, .4) * s, min(H - 0.3, 3.0)), (1.0, 0.7, 0.4), shadow_soft_size=0.08); d["lamp_w"] = round(e)
    elif mode == "night_ir":
        ns.set_world(sc, (0.6, 0.7, 1.0), rng.uniform(0.003, 0.02))
        e = math.exp(rng.uniform(math.log(60), math.log(1100))); cls = "weak" if e < 150 else "medium" if e < 450 else "strong"
        off = Vector((rng.uniform(-.2, .2), rng.uniform(-.2, .2), -0.05)); _lamp('POINT', "ir", e, tuple(Vector(cam.location) + off), (1, 1, 1), shadow_soft_size=0.05)
        d.update(ir_w=round(e), ir=cls)
    return d

def auto_exposure(sc, mask, path, lo=-1.5):
    """What the camera's auto exposure does: a quick low-resolution preview, mean linear brightness inside the stall zone, exposure set so
    that it lands near middle grey (limited to -1.5 .. +3.5 stops). Returns the exposure in stops."""
    import numpy as np; from PIL import Image
    sc.view_settings.exposure = 0.0
    old = (sc.render.resolution_percentage, sc.cycles.samples, sc.cycles.use_denoising); sc.render.resolution_percentage = 25; sc.cycles.samples = 6; sc.cycles.use_denoising = False
    ns.render(sc, path); a = np.asarray(Image.open(path).convert("L")).astype(float) / 255.0
    sc.render.resolution_percentage, sc.cycles.samples, sc.cycles.use_denoising = old
    mk = mask[::4, ::4] > 0
    if mk.shape != a.shape: mk = np.ones_like(a, dtype=bool)
    lin = np.clip(a[mk] ** 2.2, 0, 1) if mk.any() else np.clip(a ** 2.2, 0, 1); m = max(float(lin.mean()), 1e-4)
    ev = max(lo, min(3.5, math.log2(0.18 / m))); sc.view_settings.exposure = ev; return ev
