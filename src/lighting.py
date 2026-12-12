"""NOCTALO-22 lighting (task 5): 20 light presets in 4 categories + a model of a real surveillance camera.

PRESETS  every preset = one light situation: what lights are made in the scene (setup) and how the camera behaves under it (cam overrides).
SHARES   share of each category in the dataset (parameters, default day 35 / twilight 15 / artificial 20 / night 30 %), WEIGHTS = share of a
         preset inside its category. pick(rng, shares) draws a preset name; set from the command line with parse_shares("day=.4,night=.25,...").
Units    all lights are given in lux on the scene (LUX_PER_UNIT lux = 1 Blender sun unit, so a sunny day is sun strength 4.0), the render is a
         scene-linear float image, and everything a camera does with it happens afterwards in develop():
         auto exposure (centre-weighted, limited shutter range, then gain up to 36 dB), auto white balance (gray world, R/B axis only, so green
         fluorescent tint and mixed light survive), shot + read noise that grows with the gain, ISP denoise, desaturation in the dark, tone curve,
         IR mode (monochrome, IR-cut filter out) and optics (veiling glare, bloom, vignette).
Use      sc, cam = ... (scene with stall, horse, camera built as in gen.py)  ->  d = setup(sc, rng, cam, st, "day_sun_hard", focus=(x, y, z))
         lin = render_linear(sc, path)  ->  im, info = develop(lin, d["cam"], rng)  ->  finish(im, rng)
"""
import math, random, os
import numpy as np, cv2, bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import nocta_synth as ns

CLEAN = os.environ.get("NOCTA_CLEAN") == "1"   # reference frames: no sensor noise, glare, vignette, blur, JPEG or on-screen text (exposure and white balance stay)
LUX_PER_UNIT = 25000.0                     # lux in one Blender sun unit (sunny day: sun 4.0 = 100 klux)
# Blender light power -> irradiance (measured): sun S: E = S;  point/spot P: E = P / (4 pi d^2);  area P: E = P / (pi d^2)   [units of sun strength]
def _E(lux): return lux / LUX_PER_UNIT
def P_point(lux, d): return _E(lux) * 4 * math.pi * d * d
def P_area(lux, d): return _E(lux) * math.pi * d * d

# ---------------------------------------------------------------- shares (parameters)
SHARES = {"day": 0.35, "twilight": 0.15, "artificial": 0.20, "night": 0.30}
WEIGHTS = {  # share of the preset inside its category (normalised per category)
    "day_sun_hard": .40, "day_overcast": .30, "day_aisle_door": .15, "edge_sun_glare": .08, "edge_hard_shadow": .07,
    "twilight_morning": .35, "twilight_evening": .35, "twilight_dusk_blue": .30,
    "art_fluorescent": .20, "art_led": .20, "art_incandescent": .15, "art_single_lamp": .15, "art_aisle_row": .15, "art_mixed_day_lamp": .15,
    "night_ir_weak": .20, "night_ir_medium": .25, "night_ir_strong": .15, "night_duty_lamp": .20, "night_flashlight": .08, "edge_very_dark": .12,
}

# CCTV profile (0.9): the real stall cameras are in IR night mode about half of the time (research/00_SUMMARY.md: ~50 % of real frames are night),
# so IR presets make 42 % of the frames (night .50 x IR weight .84); the remaining night is duty lamp / torch / very dark.
CCTV_SHARES = {"day": 0.27, "twilight": 0.07, "artificial": 0.16, "night": 0.50}
CCTV_WEIGHTS = {**WEIGHTS, "night_ir_weak": .26, "night_ir_medium": .36, "night_ir_strong": .22, "night_duty_lamp": .08, "night_flashlight": .03, "edge_very_dark": .02}   # v0.10: very dark 5 % -> 2 % (pure noise)

def parse_shares(s):
    """'day=.4,twilight=.1,artificial=.2,night=.3' -> dict (normalised to 1). Missing categories keep their default."""
    d = dict(SHARES)
    for kv in filter(None, (s or "").split(",")):
        k, v = kv.split("="); assert k.strip() in SHARES, f"unknown category {k!r}; known: {', '.join(SHARES)}"; d[k.strip()] = float(v)
    t = sum(d.values()); return {k: v / t for k, v in d.items()}

def preset_probs(shares=None, weights=None):
    """name -> probability of that preset in the dataset (category share x weight inside the category)."""
    sh = shares or SHARES; wt = weights or WEIGHTS; out = {}
    for c in sh:
        names = [n for n, p in PRESETS.items() if p["cat"] == c]; tw = sum(wt[n] for n in names) or 1.0
        for n in names: out[n] = sh[c] * wt[n] / tw
    t = sum(out.values()); return {n: v / t for n, v in out.items()}

def pick(rng, shares=None, weights=None):
    pr = preset_probs(shares, weights); return rng.choices(list(pr), weights=list(pr.values()))[0]

# ---------------------------------------------------------------- colour
def kelvin(K, tint=(1.0, 1.0, 1.0)):
    """Colour temperature -> linear RGB with max 1 (Tanner Helland fit), tint multiplies the channels (e.g. green for fluorescent)."""
    t = K / 100.0
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255 if t >= 66 else 0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    c = [min(max(v, 0), 255) / 255.0 for v in (r, g, b)]; c = [((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c]
    c = [x * k for x, k in zip(c, tint)]; m = max(c); return tuple(x / m for x in c)

# ---------------------------------------------------------------- scene helpers
class Ctx:
    """What the presets need to know about the built scene."""
    def __init__(s, sc, rng, cam, st, focus):
        s.sc, s.rng, s.cam, s.st, s.focus = sc, rng, cam, st, Vector(focus); s.made = []
        s.hx, s.hy, s.H = st.hx, st.hy, st.H; s.room = st.room; s.win = st.room.get("window") or {}
        s.has_window = "center" in s.win; s.ceiling = bool(st.room.get("ceiling"))
        s.Wc = Vector(s.win["center"]) if s.has_window else None
        s.nin = Vector((s.win["normal"][0], s.win["normal"][1], 0)) if s.has_window else None       # points into the room
        nb = st.P.get("nb", ""); s.xl = -3 * s.hx if "L" in nb else -s.hx; s.xr = 3 * s.hx if "R" in nb else s.hx
        aw = st.info.get("aisle_w"); s.has_aisle = aw is not None; s.aisle_w = aw or 2.6; s.yf = -s.hy - s.aisle_w       # far wall of the aisle
        s.lamp_z = min(s.H - 0.2, 3.4)

def _link(c, o): c.made.append(o); return o

def clear_lights(c):
    """Remove everything setup() added (lights, emitters, flags) so that another light can be set up in the same scene."""
    for o in c.made:
        try: bpy.data.objects.remove(o, do_unlink=True)
        except Exception: pass
    c.made.clear()

def lamp(c, kind, name, power, loc, rgb=(1, 1, 1), rot=None, **kw):
    ld = bpy.data.lights.new(name, kind); ld.energy = power; ld.color = rgb
    for k, v in kw.items(): setattr(ld, k, v)
    o = _link(c, bpy.data.objects.new(name, ld)); bpy.context.scene.collection.objects.link(o); o.location = loc
    if rot is not None: o.rotation_euler = rot
    return o

def aim(d): return Vector(d).normalized().to_track_quat('-Z', 'Y').to_euler()           # lamp whose -Z axis points along d

def emit_mat(name, rgb, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (*rgb, 1); e.inputs[1].default_value = strength
    o = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(e.outputs[0], o.inputs[0]); return m

def emitter_plane(c, name, center, w, h, normal_xy, rgb, strength, tilt=0.0):
    """One-sided emitting rectangle (an open door or a window seen from inside) facing along normal_xy (horizontal), bottom edge at z=center.z-h/2."""
    me = bpy.data.meshes.new(name); n = Vector((normal_xy[0], normal_xy[1], 0)).normalized(); t = Vector((-n.y, n.x, 0)); up = Vector((0, 0, 1))
    vs = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]; co = [tuple(t * a + up * b) for a, b in vs]
    me.from_pydata(co, [], [(0, 3, 2, 1)] if (t.cross(up)).dot(n) < 0 else [(0, 1, 2, 3)]); me.update()
    o = _link(c, bpy.data.objects.new(name, me)); bpy.context.scene.collection.objects.link(o); o.location = center; me.materials.append(emit_mat(name, rgb, strength))
    return o

def flag(c, name, center, size, normal, rng=None):
    """Opaque card that casts shadows but cannot be seen by the camera (a hidden 'gobo' for a hard light/shadow edge)."""
    me = bpy.data.meshes.new(name); n = Vector(normal).normalized(); t1 = n.cross(Vector((0, 0, 1))); t1 = t1 if t1.length > 1e-3 else Vector((1, 0, 0)); t1.normalize(); t2 = n.cross(t1)
    co = [tuple(t1 * a + t2 * b) for a, b in ((-size, -size), (size, -size), (size, size), (-size, size))]; me.from_pydata(co, [], [(0, 1, 2, 3)]); me.update()
    o = _link(c, bpy.data.objects.new(name, me)); bpy.context.scene.collection.objects.link(o); o.location = center
    o.visible_camera = False; o.visible_diffuse = False; o.visible_glossy = False; return o

def sky(c, zenith, horizon, ground, strength):
    """Sky dome as a gradient (colours 0..1, strength = radiance of the brightest colour). Cheap, and what the camera sees through the window and the door."""
    w = c.sc.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord"); sp = nt.nodes.new("ShaderNodeSeparateXYZ"); mr = nt.nodes.new("ShaderNodeMath"); mr.operation = 'MULTIPLY_ADD'
    mr.inputs[1].default_value = 0.5; mr.inputs[2].default_value = 0.5
    cr = nt.nodes.new("ShaderNodeValToRGB"); el = cr.color_ramp.elements
    stops = [(0.0, ground), (0.485, ground), (0.515, horizon), (0.72, tuple((a + b) / 2 for a, b in zip(horizon, zenith))), (1.0, zenith)]
    el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1); el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
    for p_, col in stops[1:-1]: e = el.new(p_); e.color = (*col, 1)
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[1].default_value = strength; out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tc.outputs["Generated"], sp.inputs[0]); nt.links.new(sp.outputs[2], mr.inputs[0]); nt.links.new(mr.outputs[0], cr.inputs[0])
    nt.links.new(cr.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0])

def black_sky(c, strength=0.0, rgb=(0.02, 0.03, 0.06)): sky(c, rgb, rgb, rgb, strength)

def fixtures(c):
    """Lamp housings the stall builder made (stalls.build_ceiling): list of (kind, location). kind: tube / bulb / shade."""
    out = []
    for o in bpy.data.objects:
        if o.name.startswith("lamp_tube"): out.append(("tube", Vector(o.location)))
        elif o.name.startswith("lamp_bulb"): out.append(("bulb", Vector(o.location)))
        elif o.name.startswith("lamp_b") and not o.name.startswith("lamp_bulb"): out.append(("shade", Vector(o.location)))
    return out

def fixtures_off():
    """Switch the glowing housings off (they are emissive meshes in the stall materials)."""
    for o in bpy.data.objects:
        if o.name.startswith("lamp_") and o.type == 'MESH':
            for m in o.data.materials:
                if m and m.use_nodes:
                    b = m.node_tree.nodes.get("Principled BSDF")
                    if b: b.inputs["Emission Strength"].default_value = 0.0

def fixtures_glow(rgb, strength):
    for o in bpy.data.objects:
        if o.name.startswith("lamp_") and o.type == 'MESH' and not o.name.startswith("lamp_cage") and not o.name.startswith("lamp_shade"):
            for m in o.data.materials:
                if m and m.use_nodes:
                    b = m.node_tree.nodes.get("Principled BSDF")
                    if b: b.inputs["Emission Color"].default_value = (*rgb, 1); b.inputs["Emission Strength"].default_value = strength

def ceiling_spots(c, n, z=None, margin=0.5):
    """n lamp positions above the stall: the fixtures of the stall if it has enough of them, else spread over the footprint."""
    fx = fixtures(c)
    if len(fx) >= n: return [f[1] for f in fx[:n]]
    r = c.rng; z = z or c.lamp_z; pts = [f[1] for f in fx]
    while len(pts) < n: pts.append(Vector((r.uniform(-.45, .45) * c.hx * 2 * (1 if c.hx < 2.2 else 1), r.uniform(-.35, .35) * c.hy * 2, z)))
    return pts

def sun_through_window(c, elev_deg, az_jitter, lux, rgb, angle_deg, target=None):
    """Sun whose rays pass the window and fall on `target` (default: near the horse). Returns the sun object, or None if there is no window."""
    if not c.has_window: return None
    tg = Vector(target) if target is not None else c.focus + Vector((c.rng.uniform(-.6, .6), c.rng.uniform(-.6, .6), 0)); tg.z = 0.0
    d = (tg - c.Wc); d.z = 0; d = d.normalized() if d.length > 1e-3 else c.nin
    a = math.radians(az_jitter); d = Vector((d.x * math.cos(a) - d.y * math.sin(a), d.x * math.sin(a) + d.y * math.cos(a), 0)); el = math.radians(elev_deg)
    d = d * math.cos(el) + Vector((0, 0, -math.sin(el)))
    return lamp(c, 'SUN', "sun", lux / LUX_PER_UNIT, (0, 0, 10), rgb, aim(d), angle=math.radians(angle_deg)), d

def door_light(c, radiance, rgb, w=None, h=None, sun_lux=0.0, sun_rgb=(1, .95, .85), sun_elev=30.0):
    """Open door at the far wall of the aisle: a glowing rectangle (what the camera sees and what lights the aisle) and, for direct sun, a spot that
    throws a patch of light along the aisle. Needs an aisle; returns the description."""
    if not c.has_aisle: return None
    r = c.rng; w = w or r.uniform(1.4, 2.4); h = h or r.uniform(2.1, 2.5); x = r.uniform(c.xl + w / 2 + .6, c.xr - w / 2 - .6) if c.xr - c.xl > w + 1.4 else (c.xl + c.xr) / 2
    emitter_plane(c, "door_open", (x, c.yf + 0.03, h / 2), w, h, (0, 1), rgb, radiance)
    d = dict(door_x=round(x, 2), door_radiance=round(radiance, 3))
    if sun_lux > 0:
        dr = Vector((r.uniform(-.35, .35), 1.0, -math.tan(math.radians(sun_elev)))).normalized(); dist = 3.0
        lamp(c, 'SPOT', "door_sun", P_point(sun_lux, dist), (x, c.yf + 0.1, h * 0.55), sun_rgb, aim(dr), spot_size=math.radians(r.uniform(42, 60)), spot_blend=0.04, shadow_soft_size=0.05)
        d["door_sun_lux"] = round(sun_lux)
    return d

# ---------------------------------------------------------------- presets
PRESETS = {}
def preset(name, cat, mode="color", ir=False, desc="", **cam):
    def deco(fn): PRESETS[name] = dict(cat=cat, mode=mode, ir=ir, desc=desc, cam=cam, setup=fn); return fn
    return deco

def U(r, a, b): return r.uniform(a, b)
def LU(r, a, b): return math.exp(r.uniform(math.log(a), math.log(b)))          # log-uniform

SKY_CLEAR = dict(zenith=(0.16, 0.34, 0.9), horizon=(0.62, 0.78, 1.0), ground=(0.32, 0.27, 0.2))

# ---- 1. daylight
@preset("day_sun_hard", "day", desc="sunny day: hard shadows, bright patches from the window and the open door", awb_k=(.8, .95))
def _(c):
    r = c.rng; lux = U(r, 80e3, 110e3); sky_lux = U(r, 12e3, 25e3); sky(c, **SKY_CLEAR, strength=sky_lux / LUX_PER_UNIT / math.pi * 2.2)
    d = dict(sun_lux=round(lux), sky_lux=round(sky_lux)); res = sun_through_window(c, U(r, 38, 62), U(r, -25, 25), lux, kelvin(5600), U(r, .25, .6))
    d["sun_through_window"] = bool(res)
    if not c.has_window and not c.ceiling: lamp(c, 'SUN', "sun", lux / LUX_PER_UNIT, (0, 0, 10), kelvin(5600), (U(r, .5, .9), 0, U(r, 0, 6.28)), angle=math.radians(.4))
    dd = door_light(c, U(r, .7, 1.2), (1.0, .98, .92), sun_lux=U(r, 40e3, 80e3), sun_elev=U(r, 25, 45)); d.update(dd or {})
    if res is None and dd is None: sky(c, **SKY_CLEAR, strength=0.6); d["note"] = "no window/aisle door: sky only"
    return d

@preset("day_overcast", "day", desc="overcast day: soft light, no hard shadows", awb_k=(.85, 1.0))
def _(c):
    r = c.rng; sky_lux = U(r, 10e3, 28e3); g = U(r, .72, .86)
    sky(c, (g, g + .01, g + .04), (g * .78, g * .8, g * .84), (0.28, 0.26, 0.22), strength=sky_lux / LUX_PER_UNIT / math.pi * 1.6)
    d = dict(sky_lux=round(sky_lux)); dd = door_light(c, U(r, .22, .4), (.92, .95, 1.0)); d.update(dd or {})
    if c.has_window:                                                      # the dome alone leaves the stall noisy and dark: soft fill on the window
        lamp(c, 'AREA', "sky_fill", P_area(sky_lux * .04, 2.0), tuple(c.Wc - c.nin * .4), (.9, .94, 1), aim((c.nin.x, c.nin.y, -.3)), shape='RECTANGLE', size=c.win["w"] * 1.3, size_y=c.win["h"] * 1.3)
    return d

@preset("day_aisle_door", "day", desc="daylight from the open door at the end of the aisle, the window is shut; light comes from the side through the bars", awb_k=(.75, .95))
def _(c):
    r = c.rng; black_sky(c, 0.0); outdoor = U(r, .45, 1.1)
    if c.has_window: _shut_window(c)
    dd = door_light(c, outdoor, (1.0, .97, .9), sun_lux=U(r, 30e3, 80e3) if r.random() < .6 else 0.0, sun_elev=U(r, 20, 40))
    if dd is None:                                                         # no aisle: open the wall on the stall's front instead (a plain light from the side)
        lamp(c, 'AREA', "door_fill", P_area(U(r, 800, 2500), 2.5), (0, -c.hy - 1.2, 1.4), (1, .97, .92), aim((0, 1, -.1)), shape='RECTANGLE', size=1.6, size_y=2.2); dd = dict(door="area fill")
    return dd

def _shut_window(c):
    """Close the window opening with an opaque board (night, artificial light, aisle-door daylight)."""
    w = c.win; ctr = Vector(w["center"]); m = ns.mat("board", (.25, .25, .23), .9)
    o = ns.box("window_board", (w["w"] + .2, .08, w["h"] + .2), (ctr.x, ctr.y, ctr.z), m); o.rotation_euler = (0, 0, w["yaw"]); c.made.append(o)

@preset("edge_sun_glare", "day", desc="EDGE: low sun straight into the lens - the window and sun patches blow out and bloom softly, contrast washed out by veiling glare (no streaks or ghosts)", awb_k=(.7, .9), veil=(.12, .25))
def _(c):
    r = c.rng; lux = U(r, 70e3, 100e3); sky(c, **SKY_CLEAR, strength=U(r, .2, .35))
    res = sun_through_window(c, U(r, 14, 28), U(r, -30, 30), lux, kelvin(5300), U(r, .3, .7)); dd = door_light(c, U(r, .8, 1.4), (1, .97, .9), sun_lux=U(r, 40e3, 80e3), sun_elev=U(r, 15, 30))
    c.cam_over = dict(bloom=dict(thr=U(r, .6, 1.0), k1=U(r, .25, .45), k2=U(r, .2, .4), k3=U(r, .1, .25)))
    return dict(sun_lux=round(lux), sun_through_window=bool(res), **(dd or {}))

@preset("edge_hard_shadow", "day", desc="EDGE: a sharp border between light and shadow cuts the horse (hidden flag in front of the sun)", awb_k=(.8, .95))
def _(c):
    r = c.rng; lux = U(r, 85e3, 110e3); sky(c, **SKY_CLEAR, strength=U(r, .1, .18))                # little sky light: the shadow side is really dark
    f = c.focus; elev = U(r, 35, 55)
    if c.has_window: dirv = (f - c.Wc); dirv.z = 0; dirv = dirv.normalized()
    else: a = U(r, 0, 6.28); dirv = Vector((math.cos(a), math.sin(a), 0))
    d3 = dirv * math.cos(math.radians(elev)) + Vector((0, 0, -math.sin(math.radians(elev))))
    lamp(c, 'SUN', "sun", lux / LUX_PER_UNIT, (0, 0, 10), kelvin(5600), aim(d3), angle=math.radians(.15))
    back = -d3; side = Vector((-dirv.y, dirv.x, 0)); off = U(r, -.25, .25)                                     # card between the sun and the horse, edge through the body
    tgt = f + Vector((0, 0, .8)) + side * off; fl = flag(c, "gobo", tgt + back * 1.0 - side * 1.6, 1.6, d3); fl.location = tgt + back * 1.0 - side * 1.6
    dd = door_light(c, U(r, .25, .5), (1, .97, .92)); return dict(sun_lux=round(lux), edge_offset_m=round(off, 2), **(dd or {}))

# ---- 2. morning, evening, dusk
def _low_sun(c, K, lux, elev, sky_cols, sky_lux, light_tint=(1, 1, 1)):
    r = c.rng; sky(c, **sky_cols, strength=sky_lux / LUX_PER_UNIT / math.pi * 2.0)
    if c.has_window:
        res = sun_through_window(c, elev, U(r, -35, 35), lux, kelvin(K), U(r, .3, .6), target=c.focus + Vector((U(r, -1, 1), U(r, -.8, .8), 0)))
        lamp(c, 'AREA', "sky_fill", P_area(sky_lux * .06, 2.0), tuple(c.Wc - c.nin * .4), (.62, .72, 1), aim((c.nin.x, c.nin.y, -.25)), shape='RECTANGLE', size=c.win["w"] * 1.3, size_y=c.win["h"] * 1.3)
    elif not c.ceiling: lamp(c, 'SUN', "sun", lux / LUX_PER_UNIT, (0, 0, 10), kelvin(K), (math.radians(90 - elev), 0, U(r, 0, 6.28)), angle=math.radians(.4))
    dd = door_light(c, U(r, .08, .2), tuple(.9 * x + .1 * y for x, y in zip(kelvin(K), (.7, .8, 1))), sun_lux=lux * U(r, .5, 1.0) if r.random() < .5 else 0.0, sun_rgb=kelvin(K), sun_elev=max(3, elev))
    return dict(sun_lux=round(lux), sun_elev=round(elev, 1), sun_K=K, sky_lux=round(sky_lux), **(dd or {}))

@preset("twilight_morning", "twilight", desc="morning: low warm sun, long patch of light, pale peach horizon", awb_k=(.6, .85))
def _(c):
    r = c.rng; return _low_sun(c, int(U(r, 3300, 4300)), U(r, 4e3, 12e3), U(r, 4, 12), dict(zenith=(.22, .4, .9), horizon=(.95, .75, .58), ground=(.3, .25, .2)), U(r, 2.5e3, 6e3))

@preset("twilight_evening", "twilight", desc="evening: very low orange sun, red-orange horizon, stall already in half-dark", awb_k=(.5, .8))
def _(c):
    r = c.rng; return _low_sun(c, int(U(r, 2300, 3100)), U(r, 1.5e3, 6e3), U(r, 1.5, 7), dict(zenith=(.2, .3, .7), horizon=(1., .55, .32), ground=(.22, .17, .14)), U(r, 700, 2500))

@preset("twilight_dusk_blue", "twilight", desc="dusk: blue light outside, the stall is dark (the camera lifts it with gain)", awb_k=(.55, .8))
def _(c):
    r = c.rng; sky_lux = LU(r, 25, 220); sky(c, (.07, .12, .42), (.32, .42, .8), (.06, .06, .09), strength=sky_lux / LUX_PER_UNIT / math.pi * 2.0)
    d = dict(sky_lux=round(sky_lux)); dd = door_light(c, sky_lux / LUX_PER_UNIT / math.pi * U(r, 1.2, 1.8), (.45, .58, 1.0)); d.update(dd or {})
    if c.has_window: lamp(c, 'AREA', "sky_fill", P_area(sky_lux * .5, 2.0), tuple(c.Wc - c.nin * .4), (.5, .62, 1), aim((c.nin.x, c.nin.y, -.25)), shape='RECTANGLE', size=c.win["w"] * 1.3, size_y=c.win["h"] * 1.3)
    return d

# ---- 3. artificial light
def _dark_world(c, lux=0.0):
    black_sky(c, 0.0); (c.has_window and _shut_window(c))

def _lamps_at(c, kind, lux_floor, rgb, n, **kw):
    """n lamps at the housing positions; lux_floor is the illuminance straight under ONE lamp on the floor."""
    out = []
    for p in ceiling_spots(c, n):
        h = max(p.z - 0.05, 1.5)
        if kind == "tube": lamp(c, 'AREA', "tube", P_area(lux_floor, h), (p.x, p.y, p.z - .04), rgb, (0, 0, c.rng.choice([0, math.pi / 2])), shape='RECTANGLE', size=1.2, size_y=.08, **kw)
        elif kind == "led_panel": lamp(c, 'AREA', "led", P_area(lux_floor, h), (p.x, p.y, p.z - .04), rgb, (0, 0, 0), shape='RECTANGLE', size=.6, size_y=.6, **kw)
        elif kind == "bulb": lamp(c, 'POINT', "bulb", P_point(lux_floor, h), (p.x, p.y, p.z - .08), rgb, shadow_soft_size=.035, **kw)
        elif kind == "spot": lamp(c, 'SPOT', "downlight", P_point(lux_floor, h), (p.x, p.y, p.z - .08), rgb, (0, 0, 0), spot_size=math.radians(c.rng.uniform(90, 120)), spot_blend=.5, shadow_soft_size=.05, **kw)
        out.append((round(p.x, 2), round(p.y, 2), round(p.z, 2)))
    return out

@preset("art_fluorescent", "artificial", desc="fluorescent tubes: cold, slightly green, soft shadows; rolling bands on the picture", awb_k=(.6, .85), banding=(.02, .07))
def _(c):
    r = c.rng; _dark_world(c); n = r.choice([1, 2, 2, 3]); K = int(U(r, 4800, 6500)); rgb = kelvin(K, (.9, 1.0, .9)); lux = U(r, 180, 420)
    pos = _lamps_at(c, "tube", lux, rgb, n); fixtures_glow(rgb, 8.0); return dict(lamp="fluorescent", K=K, tint="green", n=n, lux_under_one=round(lux), pos=pos)

@preset("art_led", "artificial", desc="LED lamps: neutral white, clean even light", awb_k=(.8, .95), banding=(0, .03))
def _(c):
    r = c.rng; _dark_world(c); n = r.choice([1, 2, 2, 3]); K = int(U(r, 3900, 4700)); rgb = kelvin(K); lux = U(r, 200, 480)
    pos = _lamps_at(c, r.choice(["led_panel", "tube"]), lux, rgb, n); fixtures_glow(rgb, 8.0); return dict(lamp="led", K=K, n=n, lux_under_one=round(lux), pos=pos)

@preset("art_incandescent", "artificial", desc="incandescent bulb: warm yellow, one bare bulb, hard shadows, dark corners", awb_k=(.35, .65))
def _(c):
    r = c.rng; _dark_world(c); K = int(U(r, 2500, 2900)); rgb = kelvin(K); lux = U(r, 60, 180); n = r.choice([1, 1, 2])
    pos = _lamps_at(c, "bulb", lux, rgb, n); fixtures_glow(rgb, 12.0); return dict(lamp="incandescent", K=K, n=n, lux_under_one=round(lux), pos=pos)

@preset("art_single_lamp", "artificial", desc="a single lamp above the stall: bright pool under it, dark corners and aisle", awb_k=(.6, .85))
def _(c):
    r = c.rng; _dark_world(c); K = int(U(r, 3000, 4500)); rgb = kelvin(K); lux = U(r, 150, 350)
    p = Vector((U(r, -.3, .3) * c.hx, U(r, -.2, .3) * c.hy, min(c.lamp_z, c.H - .25))); fixtures_off()
    lamp(c, 'SPOT', "stall_lamp", P_point(lux, p.z), (p.x, p.y, p.z), rgb, (0, 0, 0), spot_size=math.radians(r.uniform(100, 130)), spot_blend=.6, shadow_soft_size=.06)
    return dict(lamp="single over stall", K=K, lux_under=round(lux), pos=[round(p.x, 2), round(p.y, 2), round(p.z, 2)])

@preset("art_aisle_row", "artificial", desc="a row of lamps in the aisle: light enters the stall from the front through the bars, back wall is darker", awb_k=(.6, .85))
def _(c):
    r = c.rng; _dark_world(c); fixtures_off(); K = int(U(r, 2700, 4200)); rgb = kelvin(K); lux = U(r, 110, 260); n = max(3, int((c.xr - c.xl) / 2.0)); pos = []
    y = -c.hy - c.aisle_w * U(r, .35, .6); xs = np.linspace(c.xl + 1.0, c.xr - 1.0, n)
    for x in xs:
        z = min(c.H - .25, 3.0); lamp(c, 'POINT', "aisle_lamp", P_point(lux, z), (float(x), y, z), rgb, shadow_soft_size=.05)
        ob = ns.box("aisle_lamp_body", (.16, .16, .12), (float(x), y, z + .07), ns.mat("alb", (.2, .2, .2), .5)); c.made.append(ob)
        em = ns.sphere("aisle_lamp_glow", .05, (float(x), y, z - .02), emit_mat("alg", rgb, 15.0)); c.made.append(em); pos.append(round(float(x), 2))
    return dict(lamp="aisle row", K=K, n=n, lux_under_each=round(lux), x=pos, y=round(y, 2))

@preset("art_mixed_day_lamp", "artificial", desc="mixed light: cool daylight from the window and a warm lamp - two colour temperatures in one frame", awb_k=(.5, .75))
def _(c):
    r = c.rng; sky_lux = U(r, 8e3, 20e3); sky(c, (.45, .55, .8), (.7, .78, .95), (.3, .27, .22), strength=sky_lux / LUX_PER_UNIT / math.pi * 1.6)
    if c.has_window:
        res = sun_through_window(c, U(r, 30, 55), U(r, -30, 30), U(r, 8e3, 30e3), kelvin(6000), 1.2)
        lamp(c, 'AREA', "sky_fill", P_area(sky_lux * .05, 2.0), tuple(c.Wc - c.nin * .4), (.8, .88, 1), aim((c.nin.x, c.nin.y, -.25)), shape='RECTANGLE', size=c.win["w"] * 1.3, size_y=c.win["h"] * 1.3)
    K = int(U(r, 2600, 3100)); lux = U(r, 90, 220); fixtures_off(); pos = _lamps_at(c, "bulb", lux, kelvin(K), r.choice([1, 2])); fixtures_glow(kelvin(K), 12.0)
    return dict(sky_lux=round(sky_lux), lamp="bulb", K=K, lux_under_one=round(lux), pos=pos)

# ---- 4. night
def _ir(c, lux_at_horse, cone):
    """IR LEDs of the camera: a spot on the camera, aimed where the camera looks. lux_at_horse is the illuminance on the horse (distance camera-horse)."""
    cam = c.cam; d = (Vector(cam.location) - c.focus).length; fwd = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    off = Vector((c.rng.uniform(-.1, .1), c.rng.uniform(-.1, .1), -.04))
    lamp(c, 'SPOT', "ir", P_point(lux_at_horse, d), tuple(Vector(cam.location) + off), (1, 1, 1), aim(fwd), spot_size=math.radians(cone), spot_blend=U(c.rng, .5, 1.0), shadow_soft_size=.03)
    return dict(ir_lux_at_horse=round(lux_at_horse, 2), cam_to_horse_m=round(d, 2), cone_deg=round(cone))

def _night_world(c): black_sky(c, 0.0); (c.has_window and _shut_window(c)); fixtures_off()

@preset("night_ir_weak", "night", mode="ir", ir=True, desc="night, total darkness, weak IR LEDs: dim grey picture, strong noise at full gain", ae_target=(.38, .46))
def _(c): _night_world(c); r = c.rng; return dict(ir="weak", **_ir(c, LU(r, 1.5, 4.0), U(r, 80, 140)))

@preset("night_ir_medium", "night", mode="ir", ir=True, desc="night, IR LEDs of medium strength: black and white, hot spot in the middle, falling off to the sides", ae_target=(.4, .5))
def _(c): _night_world(c); r = c.rng; return dict(ir="medium", **_ir(c, LU(r, 7, 22), U(r, 90, 150)))

@preset("night_ir_strong", "night", mode="ir", ir=True, desc="night, strong IR LEDs: bright, the near parts burn out, contrasty black and white", ae_target=(.42, .52))
def _(c): _night_world(c); r = c.rng; return dict(ir="strong", **_ir(c, LU(r, 40, 120), U(r, 100, 160)))

@preset("night_duty_lamp", "night", desc="night, a dim duty lamp in the aisle: colour picture, heavy noise and washed-out colour", awb_k=(.4, .7), ae_target=(.36, .44))
def _(c):
    r = c.rng; _night_world(c); K = int(U(r, 2700, 4200)); rgb = kelvin(K); lux = LU(r, .25, 1.0); x = U(r, c.xl + 1, c.xr - 1) if c.has_aisle else 0.0; y = -c.hy - c.aisle_w * .5; z = min(c.H - .3, 2.8)
    lamp(c, 'POINT', "duty_lamp", P_point(lux, z), (x, y, z), rgb, shadow_soft_size=.05)
    em = ns.sphere("duty_glow", .05, (x, y, z - .02), emit_mat("duty", rgb, 4.0)); c.made.append(em)
    return dict(lamp="duty", K=K, lux_under=round(lux, 1), pos=[round(x, 2), round(y, 2), round(z, 2)])

@preset("night_flashlight", "night", desc="night, a person with a torch: narrow bright cone, the rest is black, colour with strong noise", awb_k=(.4, .7), ae_target=(.34, .42))
def _(c):
    r = c.rng; _night_world(c); K = int(U(r, 4800, 6500)); rgb = kelvin(K); p = c.person if getattr(c, "person", None) else (c.hx * .6, -c.hy - 1.1)
    hand = Vector((p[0] + .2, p[1] + .05, 1.05)); tgt = c.focus + Vector((U(r, -.4, .4), U(r, -.3, .3), .6)); d = (tgt - hand).length; lux = LU(r, 4, 18)
    lamp(c, 'SPOT', "torch", P_point(lux, d), tuple(hand), rgb, aim(tgt - hand), spot_size=math.radians(U(r, 14, 24)), spot_blend=U(r, .25, .6), shadow_soft_size=.02)
    em = ns.sphere("torch_glow", .025, tuple(hand), emit_mat("torch", rgb, 60.0)); c.made.append(em)
    return dict(lamp="torch", K=K, lux_on_target=round(lux), dist_m=round(d, 2), hand=[round(v, 2) for v in hand])

@preset("edge_very_dark", "night", desc="EDGE: almost no light at all (no IR, no lamp): the frame is nearly black noise with a faint shape", awb_k=(.3, .6), ae_target=(.3, .4))
def _(c):
    r = c.rng; _night_world(c); lux = LU(r, .03, .25); x = U(r, c.xl + 1, c.xr - 1) if c.has_aisle else 0.0; y = -c.hy - c.aisle_w * .5; z = min(c.H - .3, 3.0)
    lamp(c, 'POINT', "far_glow", P_point(lux, z), (x, y, z), kelvin(3000), shadow_soft_size=.1); sky(c, (.02, .03, .08), (.03, .04, .09), (.01, .01, .01), strength=U(r, 3e-5, 3e-4))
    return dict(lux_under=round(lux, 3))

def categories(): return list(SHARES)
def names(cat=None): return [n for n, p in PRESETS.items() if cat is None or p["cat"] == cat]

def setup(sc, rng, cam, st, name, focus, person=None):
    """Create the lights of preset `name` in the built scene. focus: a point on the horse (centre of the body). person: (x, y) of a person in the aisle
    (the torch preset holds the light there). Returns the description for the meta file, including d["cam"] with the camera model for develop()."""
    p = PRESETS[name]; c = Ctx(sc, rng, cam, st, focus); c.person = person; c.cam_over = {}
    sc.view_settings.exposure = 0.0
    d = p["setup"](c); d = dict(d or {}); d.update(preset=name, category=p["cat"], mode=p["mode"])
    d["cam"] = sample_camera(rng, p["mode"], {**p["cam"], **c.cam_over}); d["_ctx"] = c
    return d

# ---------------------------------------------------------------- the camera
CAM_DEFAULT = dict(ae_target=(.40, .50), awb_k=(.7, .95), sat=(.8, 1.1), contrast=(.05, .3), nf=(2000, 4500), read=(2.5, 4.5), nr=(.2, .7), veil=(.004, .02),
                   vignette=(0.0, .4), black=(0, 6), banding=(0, 0), ae_bias=.25, ae_jitter=.1, meter_sigma=(.4, .7))
X0 = 0.18 / (0.3 * _E(100.0) / math.pi)     # exposure multiplier that makes a 100 lux scene mid-grey with the slowest shutter and no gain
SHUTTER_STOPS = 11.0                        # fastest shutter (and iris) reaches this many stops below X0
GAIN_MAX = 64.0                             # 36 dB

def sample_camera(rng, mode, over=None):
    """Draw one camera: sensor, ISP and tuning differ from camera to camera (not tuned to one model). `over` = preset overrides, a number or a (lo, hi) range."""
    P = {**CAM_DEFAULT, **(over or {})}; out = {}
    for k, v in P.items(): out[k] = rng.uniform(*v) if isinstance(v, tuple) and len(v) == 2 and not isinstance(v[0], (tuple, list)) else v
    out["ae_bias"] = rng.gauss(0, P["ae_bias"]) if not isinstance(P["ae_bias"], tuple) else rng.uniform(*P["ae_bias"])
    out["mode"] = mode; out["seed"] = rng.randint(0, 10**9); out["awb_err"] = (rng.gauss(0, .05), rng.gauss(0, .05)); out["banding_phase"] = rng.uniform(0, 6.28); out["banding_period"] = rng.uniform(60, 220)
    return out

def render_linear(sc, path):
    """Render a scene-linear float image (no exposure, no view transform): HxWx3 float32. Writes an EXR to `path` (kept off the disk afterwards)."""
    s = sc.render.image_settings; old = (s.file_format, s.color_depth, sc.render.filepath)
    s.file_format = 'OPEN_EXR'; s.color_depth = '32'; sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path); W, H = im.size; a = np.empty(W * H * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    s.file_format, s.color_depth, sc.render.filepath = old
    try: os.remove(path)
    except OSError: pass
    return np.ascontiguousarray(a.reshape(H, W, 4)[::-1, :, :3])

def _blur(a, sigma): return cv2.GaussianBlur(a, (0, 0), sigmaX=max(sigma, 0.01), borderType=cv2.BORDER_REFLECT)

def optics(a, P, rng):
    """Lens: veiling glare (a few % of the light spreads over the frame), vignette, bloom of bright areas."""
    H, W, _ = a.shape; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    a = a * (1 - P["vignette"] * r2 / 2)[..., None]
    bl = P.get("bloom")                                                                                         # bloom of the real bright areas (window, sun patches): no synthetic source
    if bl:
        hot = np.clip(a - bl["thr"], 0, None)
        a = a + bl["k1"] * _blur(hot, 0.012 * W) + bl["k2"] * _blur(hot, 0.05 * W) + bl["k3"] * _blur(hot, 0.15 * W)
    v = P["veil"]; a = a * (1 - v) + _blur(a, 0.12 * W) * v                                                       # veiling glare
    return a

def meter(L, P, rng):
    """Auto exposure: centre-weighted metering on a small copy; finds the exposure multiplier at which the weighted mean of the CLIPPED, gamma-encoded
    picture reaches the camera's target (a bright window therefore cannot pull the whole picture down more than its clipped value)."""
    sm = cv2.resize(L, (160, 120), interpolation=cv2.INTER_AREA); yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
    w = np.exp(-(((xx - 80) / 80) ** 2 + ((yy - 60) / 60) ** 2) / (2 * P["meter_sigma"] ** 2)); w /= w.sum(); lo, hi = -30.0, 30.0
    for _ in range(40):
        m = (lo + hi) / 2; f = float((w * np.clip(sm * 2.0 ** m, 0, 1) ** (1 / 2.2)).sum())
        if f < P["ae_target"]: lo = m
        else: hi = m
    return 2.0 ** ((lo + hi) / 2)

def develop(lin, P, rng=None, salt=0):
    """Scene-linear render -> what the camera outputs (8-bit RGB). Returns (PIL image, info dict)."""
    rng = rng or random.Random(P["seed"]); nrng = np.random.default_rng(P["seed"] + 7919 * (salt + 1)); jr = random.Random(P["seed"] + 31 * salt)
    a = np.asarray(lin, np.float32) if CLEAN else optics(np.asarray(lin, np.float32), P, rng); H, W, _ = a.shape; mono = P["mode"] == "ir"
    if mono: a = np.repeat(a.mean(axis=2, keepdims=True), 3, axis=2)                          # IR-cut filter out: all channels see the same IR light
    L = a.mean(axis=2)
    # --- auto exposure: shutter first, then gain
    X = meter(L, P, rng) * 2.0 ** (P["ae_bias"] + jr.gauss(0, P["ae_jitter"])); Xmin, Xmax = X0 / 2.0 ** SHUTTER_STOPS, X0 * GAIN_MAX
    Xc = min(max(X, Xmin), Xmax); gain = max(1.0, Xc / X0); shutter = min(Xc, X0) / X0 / 25.0
    s = a * Xc                                                                                         # sensor signal, 1.0 = full scale
    # --- sensor: shot noise (grows with gain: fewer photons per output level) + read noise, rolling flicker, row noise
    nf, rd = P["nf"], P["read"]; sd = np.sqrt(np.clip(gain * s, 0, None) / nf + (gain * rd / nf) ** 2)
    if CLEAN: sd = sd * 0.0
    amp = 0.0 if CLEAN else float(P["banding"])
    if amp > 0:
        yy = np.arange(H, dtype=np.float32)[:, None, None]
        s = s * (1 + amp * np.sin(2 * math.pi * yy / P["banding_period"] + P["banding_phase"]))
    n = nrng.normal(0, 1, s.shape).astype(np.float32)
    if mono: n[...] = n[..., :1]
    n = _blur(n, 0.7) * 1.6                                                                            # demosaic correlates the noise
    s = s + n * sd
    if gain > 12: s = s + nrng.normal(0, 1, (H, 1, 1)).astype(np.float32) * (0.15 * float(sd.mean()))     # row noise at high gain
    s = np.clip(s, 0, 1)                                                                               # the sensor saturates per channel
    # --- ISP: denoise (smears what the noise left, stronger at high gain), white balance, colour, tone
    nr = 0.0 if CLEAN else P["nr"] * min(1.0, 0.25 + math.log2(gain + 1) / 5)
    if nr > 0.12:
        sg = float(np.median(sd)) * 2.5 * nr + 1e-4; s = cv2.bilateralFilter(s.astype(np.float32), d=5 if gain < 20 else 7, sigmaColor=sg * 2.5, sigmaSpace=1.5 + 2.0 * nr)
        if not mono: lum = s.mean(axis=2, keepdims=True); s = lum + _blur(s - lum, 0.8 + 1.8 * nr)           # chroma blotches
    gains = (1.0, 1.0, 1.0)
    if not mono:
        m = (s > 0.01) & (s < 0.92); w = np.exp(-(((np.mgrid[0:H, 0:W][1] - W / 2) / W) ** 2 + ((np.mgrid[0:H, 0:W][0] - H / 2) / H) ** 2) / 0.3)[..., None] * m.all(axis=2, keepdims=True)
        if w.sum() < 50: w = np.ones_like(w)
        mr, mg, mb = [(s[..., k:k + 1] * w).sum() / w.sum() + 1e-6 for k in range(3)]
        k = P["awb_k"]; ae_ = (0.0, 0.0) if CLEAN else P["awb_err"]; gr = np.clip((mg / mr) ** k * (1 + ae_[0]), 0.45, 3.0); gb = np.clip((mg / mb) ** k * (1 + ae_[1]), 0.45, 3.0)   # R/B only: green cast stays
        gains = (float(gr), 1.0, float(gb)); s = np.clip(s * np.array(gains, np.float32), 0, 1)
        sat = P["sat"] * float(np.clip(1.0 - 0.18 * math.log2(gain), 0.3, 1.0)); lum = (s * np.array([.2126, .7152, .0722], np.float32)).sum(axis=2, keepdims=True); s = np.clip(lum + (s - lum) * sat, 0, 1)
    y = s ** (1 / 2.2); k = P["contrast"]; y = (1 - k) * y + k * (y * y * (3 - 2 * y)); bl_ = 0.0 if CLEAN else P["black"]; y = bl_ / 255 + y * (1 - bl_ / 255)
    out = np.clip(y * 255 + 0.5, 0, 255).astype(np.uint8)
    info = dict(gain_db=round(20 * math.log10(gain), 1), shutter_s=round(shutter, 5), ev_vs_ref=round(math.log2(Xc / X0), 2), wb_gains=[round(g, 2) for g in gains], mode=P["mode"],
                noise_sd_dn=round(float(np.median(sd)) * 255, 1), clipped_pct=round(float((s.max(axis=2) >= 0.995).mean() * 100), 2), under_exposed=bool(X > Xmax * 1.0001), over_exposed=bool(X < Xmin / 1.0001))
    return Image.fromarray(out), info

def finish(im, rng, overlay=True, salt=0):
    """The camera's own softening, sharpening, JPEG and the on-screen text (same as gen.camera_effects after the sensor part)."""
    if CLEAN: return im
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    if rng.random() < 0.5: im = im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(1.0, 2.0), percent=int(rng.uniform(60, 140)), threshold=1))
    if rng.random() < 0.7:
        import io; b = io.BytesIO(); im.save(b, "JPEG", quality=rng.randint(40, 78)); b.seek(0); im = Image.open(b).convert("RGB")
    if overlay and rng.random() < 0.8:
        d = ImageDraw.Draw(im)
        try: f = ImageFont.load_default(size=14)
        except TypeError: f = ImageFont.load_default()
        ts = f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/2026 {rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}"
        d.text((im.width // 2 - 60, 8), ts, fill=(255, 255, 255), font=f, stroke_width=1, stroke_fill=(0, 0, 0))
    return im
