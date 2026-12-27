"""NOCTALO-22 synthetic generator prototype v0.4 (Blender/bpy, Cycles, GPU via Metal by default).
Scene: stall + horse (rigged model from assets/horse-rigged.blend, or the old procedural one as a fallback) + fisheye camera,
plus distractors (neighbour horse, person, bucket, feeder), optional rug, and a stall-zone mask.
Labels: keypoints projected with the same lens model as the render, visibility by ray cast,
bbox from visible mesh vertices, written in Ultralytics YOLO pose format.
"""
import bpy, bmesh, math, os, random
import numpy as np
from mathutils import Vector, Matrix

W, H = 640, 480
WALL_H = 1.3
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus",
       "r_front_hoof","l_stifle","l_hock","l_hind_hoof","r_stifle","r_hock","r_hind_hoof","l_ear","r_ear",
       "withers","croup","tail_tip"]
# Surface keypoints: visible if the first ray hit on the horse is within SURF_TOL (m) of the point.
SURF_TOL = dict(l_eye=.07, r_eye=.07, neck=.10, l_shoulder=.12, r_shoulder=.12, withers=.08, croup=.08)
# Joint keypoints (centre is inside the limb): approximate limb radius (m) at the joint, used to find the skin around it.
JOINT_R = dict(nose=.075, tail_base=.06, tail_tip=.06, l_ear=.02, r_ear=.02, l_carpus=.05, r_carpus=.05,
               l_front_hoof=.055, r_front_hoof=.055, l_stifle=.12, r_stifle=.12, l_hock=.055, r_hock=.055,
               l_hind_hoof=.055, r_hind_hoof=.055)
MIN_SKIN_FRACTION = 0.25   # share of the skin samples around a joint that must be seen (about half always face away)
INFO = {}                   # horse name -> dict(parts=set of object names, scale=float, extent=float)

# ---------------------------------------------------------------- scene basics
DEVICE = os.environ.get("NOCTA_DEVICE", "GPU").upper()     # GPU (Metal on Apple Silicon) or CPU
THREADS = int(os.environ.get("NOCTA_THREADS", "0"))        # CPU render threads, 0 = all cores
ACTIVE = {}                                                 # what reset() actually enabled: device, backend, names

def enable_gpu(sc):
    """Turn on Cycles GPU rendering (Metal). Must run after read_factory_settings, which resets the preferences.
    Returns True if a GPU device is active; otherwise the scene stays on CPU."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = 'METAL'
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == 'METAL' and "GPU" in d.name.upper()] or \
               [d for d in prefs.devices if d.type == 'METAL']
        for d in prefs.devices: d.use = d in gpus                # GPU only: no CPU in the device mix
        if not gpus: raise RuntimeError("no Metal device")
        sc.cycles.device = 'GPU'
        ACTIVE.update(device='GPU', backend='METAL', names=[d.name for d in gpus])
        return True
    except Exception as e:
        sc.cycles.device = 'CPU'; ACTIVE.update(device='CPU', backend='NONE', names=[], error=str(e))
        return False

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    INFO.clear(); ACTIVE.clear()
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    if DEVICE == 'GPU': enable_gpu(sc)
    else: sc.cycles.device = 'CPU'; ACTIVE.update(device='CPU', backend='NONE', names=[])
    sc.cycles.samples = 24
    try: sc.cycles.use_denoising = True
    except Exception: pass
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    if THREADS > 0: sc.render.threads_mode = 'FIXED'; sc.render.threads = THREADS
    else: sc.render.threads_mode = 'AUTO'
    sc.render.image_settings.file_format = 'PNG'
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new("w"); sc.world = w
    return sc

def set_world(sc, color, strength):
    w = sc.world
    try: w.use_nodes = True
    except Exception: pass
    bg = w.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (*color, 1); bg.inputs[1].default_value = strength

def mat(name, color, rough=0.8, emit=0.0, mottle=0.0):
    m = bpy.data.materials.new(name)
    try: m.use_nodes = True
    except Exception: pass
    nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1); b.inputs["Emission Strength"].default_value = emit
    if mottle:                                   # uneven colour (coat, bedding)
        noise = nt.nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = mottle
        mix = nt.nodes.new("ShaderNodeMixRGB"); mix.blend_type = 'MULTIPLY'; mix.inputs[0].default_value = 0.6
        mix.inputs[1].default_value = (*color, 1)
        nt.links.new(noise.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], b.inputs["Base Color"])
    return m

def link(o):
    bpy.context.scene.collection.objects.link(o); return o

def box(name, size, loc, m):
    me = bpy.data.meshes.new(name); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); bm.to_mesh(me); bm.free()
    o = link(bpy.data.objects.new(name, me)); o.scale = size; o.location = loc; o.data.materials.append(m); return o

def sphere(name, r, loc, m):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=r); bm.to_mesh(me); bm.free()
    o = link(bpy.data.objects.new(name, me)); o.location = loc; o.data.materials.append(m); return o

# ---------------------------------------------------------------- camera: lens models and frame size
LENS_MODELS = ("equisolid", "rectilinear", "cctv")   # equisolid fisheye r = 2 f sin(theta/2); rectilinear (ordinary wide angle) r = f tan(theta);
# cctv: wide CCTV lens with barrel distortion, r = f [(1 - a) tan(theta) + a theta] (a = 0 rectilinear, a = 1 equidistant fisheye), rendered by
# Cycles' FISHEYE_LENS_POLYNOMIAL camera with theta(r) fitted as a 4th order polynomial; project() inverts that same polynomial, so labels and render agree.

def cctv_lens(fov_deg, a, aspect_wh, sensor_mm=5.37):
    """Polynomial lens of a CCTV camera: horizontal field of view fov_deg, barrel parameter a in [0, 1], frame aspect W/H.
    Returns dict(f, a, coeffs=[c1..c4] with theta = c1 r + c2 r^2 + c3 r^3 + c4 r^4 (r in mm on the sensor), theta_max, tv_distortion_pct)."""
    import numpy as np
    sw = sensor_mm; sh = sw / aspect_wh; g = lambda t: (1 - a) * np.tan(t) + a * t
    f = sw / 2 / float(g(math.radians(fov_deg) / 2)); rc = math.hypot(sw / 2, sh / 2)
    th = np.linspace(0, 1.5, 30000); tc = float(np.interp(rc, f * g(th), th))
    tmax = min(tc * 1.08, 1.53); ts = np.linspace(0, tmax, 500); rs = f * g(ts)
    A = np.stack([rs, rs ** 2, rs ** 3, rs ** 4], 1); c = np.linalg.lstsq(A, ts, rcond=None)[0]
    d = np.polyval([4 * c[3], 3 * c[2], 2 * c[1], c[0]], rs)
    if d.min() <= 0: raise ValueError(f"cctv lens polynomial not monotonic (fov {fov_deg}, a {a})")
    tv = 100 * (1 - f * g(tc) / (f * math.tan(tc)))            # how much shorter the corner radius is than for a rectilinear lens of the same f
    return dict(f=float(f), a=float(a), coeffs=[float(x) for x in c], theta_max=float(tmax), r_max=float(f * g(tmax)), tv_distortion_pct=round(tv, 1))

def set_resolution(w, h):
    """Frame size in pixels. reset() reads it, so call it before reset(); project(), zone_polygon() and the labels follow."""
    global W, H
    W, H = int(w), int(h)

def make_camera(sc, pos, target, lens_mm=2.2, sensor_mm=5.37, model="equisolid", fov_deg=None, barrel=0.4, roll_deg=0.0):
    """model "equisolid": fisheye, lens_mm is the focal length (200 degree circle). model "rectilinear": ordinary perspective lens;
    give fov_deg (horizontal field of view, 90-120 for a wide angle) and the focal length follows from the sensor width.
    model "cctv": wide lens with barrel distortion (see cctv_lens): fov_deg = horizontal field of view, barrel = a. roll_deg turns the camera
    about its view axis (a slightly crooked mount)."""
    if model not in LENS_MODELS: raise ValueError(model)
    cd = bpy.data.cameras.new("cam"); cam = link(bpy.data.objects.new("cam", cd)); sc.camera = cam
    cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = sensor_mm
    if model == "cctv":
        L = cctv_lens(fov_deg, barrel, W / H, sensor_mm); cd.type = 'PANO'
        tgt = cd if hasattr(cd, "panorama_type") else cd.cycles
        tgt.panorama_type = 'FISHEYE_LENS_POLYNOMIAL'; tgt.fisheye_fov = 2 * L["theta_max"]
        tgt.fisheye_polynomial_k0 = 0.0                              # Cycles: theta = -(k0 + k1 r + ... + k4 r^4)
        for k, c in enumerate(L["coeffs"]): setattr(tgt, f"fisheye_polynomial_k{k + 1}", -c)
        cd.clip_start = 0.02; cd.clip_end = 100
        cam["cctv"] = dict(f=L["f"], a=L["a"], coeffs=L["coeffs"], theta_max=L["theta_max"], r_max=L["r_max"])
    elif model == "equisolid":
        cd.type = 'PANO'
        tgt = cd if hasattr(cd, "panorama_type") else cd.cycles
        tgt.panorama_type = 'FISHEYE_EQUISOLID'; tgt.fisheye_lens = lens_mm; tgt.fisheye_fov = math.radians(200)
    else:
        cd.type = 'PERSP'
        if fov_deg is not None: lens_mm = sensor_mm / 2 / math.tan(math.radians(fov_deg) / 2)
        cd.lens = lens_mm; cd.clip_start = 0.02; cd.clip_end = 100
    cam["lens_model"] = model
    cam.location = pos
    q = (Vector(target) - Vector(pos)).to_track_quat('-Z', 'Y')
    if roll_deg:
        from mathutils import Quaternion
        q = q @ Quaternion((0, 0, 1), math.radians(roll_deg))
    cam.rotation_euler = q.to_euler()
    bpy.context.view_layer.update()
    return cam

def _cctv_r(cc, theta):
    """Sensor radius (mm) at which the cctv polynomial gives `theta` (Newton from the analytic lens), None beyond the lens's field."""
    if theta > cc["theta_max"]: return None
    c1, c2, c3, c4 = cc["coeffs"]; a, f = cc["a"], cc["f"]
    r = min(f * ((1 - a) * math.tan(min(theta, 1.5)) + a * theta), cc["r_max"])
    for _ in range(30):
        e = c1 * r + c2 * r * r + c3 * r ** 3 + c4 * r ** 4 - theta; d = c1 + 2 * c2 * r + 3 * c3 * r * r + 4 * c4 * r ** 3
        if d <= 0: break
        r -= e / d
        if abs(e) < 1e-10: break
    return r

def project(cam, p):
    """World point -> (px, py) pixel by the same lens formula as the render of that camera. None if the point cannot be imaged
    (fisheye: beyond the 200 degree circle; rectilinear: behind the lens plane). Points outside the frame are returned as they are."""
    cd = cam.data; q = cam.matrix_world.inverted() @ Vector(p); sw = cd.sensor_width; sh = sw * H / W
    if cam.get("lens_model", "equisolid") == "rectilinear":
        if -q.z <= 1e-6: return None
        f = cd.lens
        return ((0.5 + (q.x / -q.z) * f / sw) * W, (0.5 - (q.y / -q.z) * f / sh) * H)
    tgt = cd if hasattr(cd, "panorama_type") else cd.cycles
    theta = math.atan2(math.hypot(q.x, q.y), -q.z); phi = math.atan2(q.y, q.x)
    if cam.get("lens_model") == "cctv":
        r = _cctv_r(cam["cctv"], theta)
        if r is None: return None
        return ((0.5 + r * math.cos(phi) / sw) * W, (0.5 - r * math.sin(phi) / sh) * H)
    if theta > tgt.fisheye_fov / 2: return None
    r = 2 * tgt.fisheye_lens * math.sin(theta / 2)
    return ((0.5 + r * math.cos(phi) / sw) * W, (0.5 - r * math.sin(phi) / sh) * H)

# ---------------------------------------------------------------- stall
def bar_panel(axis, c, t0, t1, z0, h, m, pitch=0.09, r=0.012, rails=(0.0, 1.0), rail_m=None):
    """Vertical bars of a grille from z0 up by h along a line: axis "x": from x=t0 to t1 at y=c; "y": from y=t0 to t1 at x=c.
    One object (array modifier) plus horizontal rails at the given fractions of the height."""
    L = t1 - t0; n = max(2, int(L / pitch)); step = L / n
    me = bpy.data.meshes.new("bar"); bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r, radius2=r, depth=h); bm.to_mesh(me); bm.free()
    o = link(bpy.data.objects.new("bars", me)); o.data.materials.append(m)
    o.location = (t0 + step / 2, c, z0 + h / 2) if axis == "x" else (c, t0 + step / 2, z0 + h / 2)
    a = o.modifiers.new("arr", 'ARRAY'); a.count = n; a.use_relative_offset = False; a.use_constant_offset = True
    a.constant_offset_displace = (step, 0, 0) if axis == "x" else (0, step, 0)
    for f in rails:
        z = z0 + min(max(f, 0.015 / h), 1 - 0.015 / h) * h
        box("rail", (L, 0.04, 0.035) if axis == "x" else (0.04, L, 0.035), ((t0 + t1) / 2, c, z) if axis == "x" else (c, (t0 + t1) / 2, z), rail_m or m)

def bar_material(rng):
    return mat("bar", rng.choice([(0.55, 0.57, 0.6), (0.62, 0.64, 0.66), (0.03, 0.03, 0.035), (0.08, 0.16, 0.1), (0.7, 0.7, 0.68)]), rng.uniform(0.3, 0.5))

def make_stall(sc, size=3.6, wall_h=WALL_H, style="bars", rng=random, wall_mats=None, floor_mat=None, floor_extra=6.0):
    """wall_mats: optional 4 materials for the walls (y=+s, y=-s, x=+s, x=-s), floor_mat: optional floor material (variety.py).
    style "bars": wooden lower part and a metal grille above it (pitch, height, thickness and colour vary); "solid": walls only.
    floor_extra: how far the bedding extends beyond the walls (the building around it is made by variety.build_room)."""
    s = size / 2
    bed = rng.choice([(0.72, 0.60, 0.38), (0.80, 0.72, 0.50), (0.55, 0.45, 0.28)])
    box("floor", (size + floor_extra, size + floor_extra, 0.1), (0, 0, -0.05), floor_mat or mat("floor", bed, 0.95, mottle=60))
    wm = mat("wall", rng.choice([(0.30, 0.17, 0.09), (0.45, 0.33, 0.20), (0.25, 0.25, 0.27)]), 0.7, mottle=8) if wall_mats is None else None
    for i, (x, y, sx, sy) in enumerate([(0, s, size, .06), (0, -s, size, .06), (s, 0, .06, size), (-s, 0, .06, size)]):
        box(f"wall{i}", (sx, sy, wall_h), (x, y, wall_h / 2), wm or wall_mats[i])
    if style == "bars":
        bm_ = bar_material(rng); pitch = rng.uniform(0.065, 0.11); h = rng.uniform(0.85, 1.15); r = rng.uniform(0.009, 0.014); rl = rng.choice([(0.0, 1.0), (0.0, 0.5, 1.0)])
        for ax, c in [("x", s), ("x", -s), ("y", s), ("y", -s)]:
            bar_panel(ax, c, -s, s, wall_h, h, bm_, pitch, r, rl)

# ---------------------------------------------------------------- organic solids
def build_organic(name, prims, Mw, material, voxel=0.016, smooth=4):
    """Merge ellipsoids and tapered limbs into one smooth skin (voxel remesh + smoothing).
    prims: ("ell", centre, (rx, ry, rz)) or ("bone", a, b, ra, rb, y_squash); coordinates in the local frame, Mw -> world."""
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    for p in prims:
        if p[0] == "ell":
            _, c, r = p
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0,
                                      matrix=Mw @ Matrix.Translation(c) @ Matrix.Diagonal((r[0], r[1], r[2], 1)))
        else:
            _, a, b, ra, rb, k = p; a = Vector(a); b = Vector(b); d = b - a; L = d.length
            for c, r in ((a, ra), (b, rb)):
                bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=1.0,
                                          matrix=Mw @ Matrix.Translation(c) @ Matrix.Diagonal((r, r * k, r, 1)))
            if L > 1e-5:
                mid = (a + b) / 2; R = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
                Sq = Matrix.Translation(mid) @ Matrix.Diagonal((1, k, 1, 1)) @ Matrix.Translation(-mid)
                bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=ra, radius2=rb, depth=L,
                                      matrix=Mw @ Sq @ Matrix.Translation(mid) @ R)
    bm.to_mesh(me); bm.free()
    o = link(bpy.data.objects.new(name, me)); o.data.materials.append(material)
    rm = o.modifiers.new("remesh", 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = voxel; rm.use_smooth_shade = True
    if smooth:
        sm = o.modifiers.new("smooth", 'SMOOTH'); sm.factor = 0.5; sm.iterations = smooth
    return o

# ---------------------------------------------------------------- horse
def horse_pose(kind, rng=random):
    """Joint positions in the horse-local frame (x forward, y left, z up), metres. Returns (joints, M_local)."""
    J = {}; roll = 0.0; lift = 0.0; dz = -0.75 if kind == "sternal" else 0.0
    J["chest_c"] = (.55, 0, 1.18 + dz); J["barrel_c"] = (0, 0, 1.15 + dz); J["hind_c"] = (-.55, 0, 1.20 + dz)
    J["ridge_c"] = (.42, 0, 1.50 + dz); J["neck_base"] = (.72, 0, 1.38 + dz); J["tail0"] = (-.93, 0, 1.42 + dz)
    if kind == "sternal":
        J["tail1"] = (-1.20, .10, .12); J["tail2"] = (-1.55, .25, .07)
        for s, g in (("l", 1), ("r", -1)):
            J[s+"_f"] = [(.62, .17*g, .50), (.52, .19*g, .25), (.90, .21*g, .12), (.58, .24*g, .08), (.42, .25*g, .07)]
            J[s+"_h"] = [(-.50, .19*g, .50), (-.22, .36*g, .30), (-.62, .42*g, .12), (-.30, .45*g, .07), (-.12, .46*g, .07)]
        J["poll"] = (1.10, 0, 1.20); J["nose"] = (1.48, 0, .82)
    else:
        J["tail1"] = (-1.08, 0, 1.05); J["tail2"] = (-1.12, 0, .52)
        for s, g in (("l", 1), ("r", -1)):
            j = rng.uniform(-.07, .07)
            J[s+"_f"] = [(.62, .17*g, 1.25), (.52, .17*g, 1.00), (.55 + j, .17*g, .62), (.55 + 1.6*j, .17*g, .25), (.60 + 1.8*j, .17*g, .10)]
            j = rng.uniform(-.07, .07)
            J[s+"_h"] = [(-.50, .19*g, 1.25), (-.38, .20*g, .95), (-.78 + j, .19*g, .62), (-.72 + 1.5*j, .19*g, .25), (-.66 + 1.7*j, .19*g, .10)]
        if kind == "eating": J["poll"] = (1.20, 0, .82); J["nose"] = (1.34, 0, .16)
        elif kind == "standing":
            up = rng.uniform(-.25, .1); J["poll"] = (1.22 - up * .3, 0, 1.95 + up); J["nose"] = (1.62 - up * .2, 0, 1.52 + up * 1.2)
        else:                                        # lying flat on a side
            roll = math.radians(90 if kind == "lateral_r" else -90); lift = 0.31 - 1.15
            J["poll"] = (1.32, 0, 1.48); J["nose"] = (1.80, 0, 1.25)
    # "top of the poll": points away from both the face and the neck, so it follows the head when it is lowered
    pv = Vector(J["poll"]); top = -((Vector(J["nose"]) - pv).normalized() + (Vector(J["neck_base"]) - pv).normalized())
    J["_top"] = top.normalized() if top.length > 1e-6 else Vector((0, 0, 1))
    M = Matrix.Translation((0, 0, lift)) @ Matrix.Translation((0, 0, 1.15)) @ Matrix.Rotation(roll, 4, 'X') @ Matrix.Translation((0, 0, -1.15))
    return J, M

def horse_prims(J):
    """Body, mane, tail and hoof solids for one pose."""
    top = J["_top"]; poll = Vector(J["poll"]); nose = Vector(J["nose"]); nb = Vector(J["neck_base"])
    body = [("ell", J["chest_c"], (.38, .27, .40)), ("ell", J["barrel_c"], (.50, .31, .36)), ("ell", J["hind_c"], (.40, .29, .36)),
            ("ell", J["ridge_c"], (.22, .07, .10)),
            ("bone", nb, poll, .21, .115, .60), ("bone", poll, nose, .115, .072, .75),
            ("ell", tuple(poll.lerp(nose, .28) - top * .04), (.12, .075, .12))]            # cheek / jaw
    for g in (1, -1):                                                                        # ears
        base = poll + top * .07 + Vector((0, .06 * g, 0))
        body.append(("bone", base, base + top * .15 + Vector((0, .02 * g, 0)), .035, .012, 1))
    hooves = []
    for s in "lr":
        f = J[s+"_f"]; h = J[s+"_h"]
        body += [("bone", f[0], f[1], .13, .085, 1), ("bone", f[1], f[2], .085, .05, 1), ("bone", f[2], f[3], .045, .04, 1),
                 ("bone", f[3], f[4], .042, .05, 1),
                 ("bone", h[0], h[1], .19, .12, 1), ("bone", h[1], h[2], .12, .055, 1), ("bone", h[2], h[3], .05, .04, 1),
                 ("bone", h[3], h[4], .042, .05, 1)]
        for ch in (f, h):
            a = Vector(ch[4]); d = (a - Vector(ch[3])).normalized()
            hooves.append(("bone", a, a + d * .085, .054, .068, 1))
    mane = []
    ridge_top = Vector(J["ridge_c"]) + Vector((0, 0, .09))
    for i in range(9):
        t = i / 8; c = (poll + top * .11).lerp(ridge_top, t) + Vector((0, 0, .09 * math.sin(math.pi * t)))
        mane.append(("ell", tuple(c), (.07, .03, .06)))
    mane.append(("ell", tuple(poll.lerp(nose, .12) + top * .10), (.06, .04, .04)))           # forelock
    tail = [("bone", J["tail0"], J["tail1"], .05, .085, 1), ("bone", J["tail1"], J["tail2"], .085, .045, 1)]
    return body, mane, tail, hooves

def keypoints_local(J):
    top = J["_top"]; poll = Vector(J["poll"]); nose = Vector(J["nose"]); K = {}
    e = poll.lerp(nose, 0.35) + top * .04
    K["l_eye"] = e + Vector((0, .078, 0)); K["r_eye"] = e + Vector((0, -.078, 0))
    K["nose"] = nose; K["neck"] = poll + top * .10
    K["tail_base"] = Vector(J["tail0"]); K["tail_tip"] = Vector(J["tail2"])
    K["withers"] = Vector(J["ridge_c"]) + Vector((0, 0, .095)); K["croup"] = Vector(J["hind_c"]) + Vector((.05, 0, .35))
    for s, g in (("l", 1), ("r", -1)):
        K[s+"_shoulder"] = Vector(J["chest_c"]) + Vector((.17, .24 * g, .04))
        K[s+"_carpus"] = Vector(J[s+"_f"][2]); K[s+"_front_hoof"] = Vector(J[s+"_f"][4])
        K[s+"_stifle"] = Vector(J[s+"_h"][1]); K[s+"_hock"] = Vector(J[s+"_h"][2]); K[s+"_hind_hoof"] = Vector(J[s+"_h"][4])
        K[s+"_ear"] = poll + top * .22 + Vector((0, .08 * g, 0))
    return K

COATS = {  # name: (coat, mane and tail, hooves)
    "bay": ((0.25, 0.11, 0.05), (0.02, 0.02, 0.02), (0.05, 0.04, 0.03)),
    "black": ((0.04, 0.035, 0.03), (0.02, 0.02, 0.02), (0.04, 0.04, 0.04)),
    "chestnut": ((0.40, 0.18, 0.07), (0.33, 0.15, 0.06), (0.20, 0.15, 0.10)),
    "grey": ((0.60, 0.59, 0.57), (0.75, 0.74, 0.72), (0.25, 0.24, 0.22)),
    "dark_bay": ((0.11, 0.06, 0.035), (0.02, 0.02, 0.02), (0.04, 0.04, 0.03)),
    "palomino": ((0.62, 0.45, 0.22), (0.85, 0.80, 0.68), (0.30, 0.25, 0.18)),
}

HORSE_MODEL = os.environ.get("NOCTA_HORSE", "rig").lower()   # default horse model: "rig" (assets/horse-rigged.blend) or "procedural"

def make_horse(name, kind, loc, yaw, scale=1.0, coat="bay", rug=None, rng=random, model=None, look=None):
    """Build a horse and return (name, K). model: "rig" = rigged asset, "procedural" = the old solids-based horse (fallback).
    Default comes from HORSE_MODEL / the NOCTA_HORSE environment variable."""
    model = (model or HORSE_MODEL).lower()
    if model == "procedural": return make_horse_procedural(name, kind, loc, yaw, scale=scale, coat=coat, rug=rug, rng=rng)
    if model == "rig": return make_horse_rig(name, kind, loc, yaw, scale=scale, coat=coat, rug=rug, rng=rng, look=look)
    raise ValueError("unknown horse model %r (use 'rig' or 'procedural')" % model)

def make_horse_procedural(name, kind, loc, yaw, scale=1.0, coat="bay", rug=None, rng=random):
    """Returns (name, K). rug: None or an RGB colour; the rug covers the trunk and counts as part of the horse."""
    J, Mloc = horse_pose(kind, rng)
    Mw = Matrix.Translation((loc[0], loc[1], 0)) @ Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Scale(scale, 4) @ Mloc
    body, mane, tail, hooves = horse_prims(J); c_coat, c_hair, c_hoof = COATS[coat]
    build_organic(name, body, Mw, mat(name + "_coat", c_coat, 0.5, mottle=5), voxel=0.016 * scale)
    build_organic(name + "_mane", mane, Mw, mat(name + "_hair", c_hair, 0.75), voxel=0.014 * scale, smooth=2)
    build_organic(name + "_tail", tail, Mw, mat(name + "_hair2", c_hair, 0.75), voxel=0.016 * scale, smooth=2)
    build_organic(name + "_hooves", hooves, Mw, mat(name + "_hoof", c_hoof, 0.4), voxel=0.012 * scale, smooth=1)
    parts = {name, name + "_mane", name + "_tail", name + "_hooves"}
    if rug is not None:
        g = .028
        rp = [("ell", J[k], (r[0] + g, r[1] + g, r[2] + g)) for k, r in (("chest_c", (.38, .27, .40)), ("barrel_c", (.50, .31, .36)),
                                                                        ("hind_c", (.40, .29, .36)), ("ridge_c", (.22, .07, .10)))]
        build_organic(name + "_rug", rp, Mw, mat(name + "_rugm", rug, 0.85), voxel=0.018 * scale, smooth=3); parts.add(name + "_rug")
    K = {k: Mw @ v for k, v in keypoints_local(J).items()}
    pts = [Mw @ Vector(p) for k, v in J.items() if k != "_top" for p in (v if isinstance(v, list) else [v])]
    INFO[name] = dict(model="procedural", parts=parts, scale=scale, extent=max(max(abs(p.x), abs(p.y)) for p in pts) + 0.15 * scale)
    return name, K

# ---------------------------------------------------------------- rigged horse (assets/horse-rigged.blend, Rigify rig)
HORSE_BLEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "horse-rigged.blend")
HAIR_MODE = os.environ.get("NOCTA_HAIR", "curves")        # "curves": strands from fur.py; "particles": the asset's particle hair (old)
BODY_FUR = os.environ.get("NOCTA_FUR", "0") == "1"         # 200k-strand body fur: invisible at 640x480, slow to build

MODEL_ACTIONS = ("horse.walk", "horse.trot", "horse.canter", "horse.gallop", "horse.head.shake", "horse.head.toss.up",
                 "horse.head.toss.down", "horse.head.toss.down.shake", "horse.tail.flick.left", "horse.tail.flick.right",
                 "horse.tail.flick.up")                      # animations that come with the model

LEGFIX = os.environ.get("NOCTA_LEGFIX", "1") == "1"   # v0.11m2 leg fix (no IK stretch, reach-limited foot planner); 0 = v0.11m behaviour

NOSEFIX = os.environ.get("NOCTA_NOSEFIX", "1") == "1"      # v0.12: muzzle bones follow the head, not the left ear (0 = old rig)
def _fix_nose_parent(rig):
    """Rig bug: the muzzle bones (nose.L / nose.R, ~470 vertices) and the eye bones (eye.L / eye.R, ~1270 vertices around both eyes) and
    their ORG copies are children of ORG-ear.L, so every rotation of the left ear control swung the muzzle and the eyes around the ear
    ("melted" face, lips and teeth showing, eye bulging). Re-parent every non-ear child of the ear bones to ORG-head (keep offset)."""
    vl = bpy.context.view_layer; prev = vl.objects.active; vl.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT'); eb = rig.data.edit_bones
    for e in list(eb):                                       # nose.L/R, eye.L/R and their ORG copies hang under ORG-ear.L in the model
        if e.parent is not None and e.parent.name in ("ORG-ear.L", "ORG-ear.R") and "ear" not in e.name: e.use_connect = False; e.parent = eb["ORG-head"]
    bpy.ops.object.mode_set(mode='OBJECT'); vl.objects.active = prev

def load_rig_horse(name):
    """Append the horse mesh and its rig, strip the demo animation, put the rig in its rest pose.
    Returns (mesh_object, rig_object). The mesh keeps the mane and tail hair; body fur and eyelashes are off by default."""
    with bpy.data.libraries.load(HORSE_BLEND, link=False) as (src, dst):
        dst.objects = ["horse", "horse.rig"]
        dst.actions = [a for a in src.actions if a in MODEL_ACTIONS]
    me, rig = dst.objects
    if not hasattr(load_rig_horse, "actions"): load_rig_horse.actions = {}
    load_rig_horse.actions[name] = {a.name.split(".0")[0] if a.name[-4:-3] == "." and a.name[-3:].isdigit() else a.name: a for a in dst.actions}
    for o in (me, rig): link(o)
    me.name = name; rig.name = name + "_rig"
    ad = rig.animation_data                                  # keep the drivers, drop the walk cycle and the path animation
    if ad:
        ad.action = None
        for t in list(ad.nla_tracks): ad.nla_tracks.remove(t)
    for c in list(rig.constraints): rig.constraints.remove(c)
    if NOSEFIX: _fix_nose_parent(rig)
    for pb in rig.pose.bones:
        pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0); pb.rotation_euler = (0, 0, 0); pb.scale = (1, 1, 1)
    for n in ("upper_arm_parent.L", "upper_arm_parent.R", "thigh_parent.L", "thigh_parent.R"):
        rig.pose.bones[n]["IK_FK"] = 1.0                     # FK legs: zeroed controls give the exact rest pose (the IK front legs do not)
        if LEGFIX: rig.pose.bones[n]["IK_Stretch"] = 0.0     # v0.11m2: no IK stretch (default 1.0 let the legs stretch up to 20 %)
    if LEGFIX:                                               # v0.11m2: the leg IK solver bones may not stretch either (rig default 0.1)
        for pb in rig.pose.bones:
            if pb.ik_stretch > 0 and any(k in pb.name for k in ("thigh", "lower_leg", "hind_foot", "upper_arm", "forearm", "forefoot")): pb.ik_stretch = 0.0
        for s_ in "LR":                                      # the fore IK chain is straight at rest, so the solver may bend the elbow either
            for b_ in ("MCH-forearm_ik", "MCH-forearm_ik2"):  # way (elbow / carpus hyper-extended, "rubber" fore leg); a small pre-bend of the
                _rot(rig, f"{b_}.{s_}", -8, 0, 0)            # solver bones picks the anatomical direction (elbow flexes, forearm comes forward)
    for s_ in "LR":                                          # front IK legs: in this Blender version the helper that tilts the
        for c in rig.pose.bones["MCH-forefoot_track." + s_].constraints:   # cannon towards the elbow turns it 56 degrees at rest
            if c.type == 'DAMPED_TRACK': c.influence = 0.0   # and the forelegs never straighten; without it the rest pose is exact
    rig.update_tag()
    for ps in me.particle_systems:
        ps.use_hair_dynamics = False                         # no baked simulation: hair follows the skin rigidly
        if ps.name == "horse.tail": ps.settings.child_type = 'NONE'   # one child per strand anyway; children add far flyaway strands
    for mo in me.modifiers:
        if mo.type == 'PARTICLE_SYSTEM' and mo.particle_system.name in ("body", "eyelashes"):
            mo.show_render = mo.show_viewport = BODY_FUR
        elif mo.type == 'PARTICLE_SYSTEM': mo.show_viewport = True   # mane and tail: needed to read the strand positions (co_hair)
        if mo.type == 'COLLISION': mo.show_render = mo.show_viewport = False
        if mo.type == 'SUBSURF': mo.show_render = mo.show_viewport = False   # render exactly the mesh the labels are computed on:
                                                             # subdivision shrinks thin parts (hooves, ears) by several mm
    bpy.context.view_layer.update()
    return me, rig

# Where each NOCTALO-22 point sits on the rigged model (spec section 2). Joint points are bone joints (projection of the joint
# centre); surface points are bound to skin vertices, so both follow any pose of the rig.
RIG_JOINTS = {  # keypoint -> deform bone whose head is the joint
    "l_shoulder": "DEF-upper_arm.L", "r_shoulder": "DEF-upper_arm.R",      # scapula / humerus joint (point of shoulder)
    "l_carpus": "DEF-forefoot.L", "r_carpus": "DEF-forefoot.R",            # forearm / cannon joint
    "l_stifle": "DEF-lower_leg.L", "r_stifle": "DEF-lower_leg.R",          # thigh / gaskin joint
    "l_hock": "DEF-hind_foot.L", "r_hock": "DEF-hind_foot.R",              # gaskin / hind cannon joint
}
GROUP_MARGIN = 0.025      # m: a joint's skin group = skin vertices within (distance to the nearest skin + this) of the joint centre
GROUP_SURF_R = 0.04       # m: a surface point's skin group = skin vertices within this radius (spec: 3-5 cm)
CORE_R = 0.015            # m: ... but its visibility is tested on the skin within this radius of the point (see bind_rig_keypoints)
GROUP_MIN_VERTS, GROUP_MAX_R = 12, 0.07   # where the mesh is coarse the radius grows until the group has 12 vertices (7 cm at most)
HAIR_MIN_STRANDS = 3      # a point is behind hair if at least this many strands cross its 3x3 pixel neighbourhood ...
HAIR_DEPTH = 0.015        # m: ... closer to the camera than the point by at least this much (hair lying on the skin counts)
PROBE_R = 0.015           # m: a surface point is tested on a hemisphere of this radius above the skin (and so is its marker)
MIN_PROBE_FRACTION = 0.20 # v=2 if the camera sees at least this share of that hemisphere
MIN_JOINT_FRACTION = 0.20 # v=2 if the camera sees at least this share of a joint's skin ring (about half of it always faces away)
DEBUG_FRACTIONS = os.environ.get("CHECK_VIS") == "1"   # also compute each group's visible share with hair ignored (for the report)
MIN_GROUP_FRACTION = 0.30 # spec section 3: v=2 if at least 30% of the group is seen by the camera
VG_PREFIX = "kp_"         # vertex groups on the horse mesh: kp_l_eye, kp_nose, ...

_DIRS_FINE = []
for _i in range(400):                                       # Fibonacci sphere, fine
    _z = 1 - 2 * (_i + .5) / 400; _r = math.sqrt(1 - _z * _z); _a = _i * 2.399963
    _DIRS_FINE.append(Vector((_r * math.cos(_a), _r * math.sin(_a), _z)))

def _eval_mesh(ob, dg=None):
    """Evaluated (posed) mesh of an object: (Nx3 array of world coordinates, evaluated object, temp mesh). Caller clears the mesh."""
    dg = dg or bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); m = ev.to_mesh()
    co = np.empty(len(m.vertices) * 3, dtype=np.float64); m.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    M = np.array(ev.matrix_world); return co @ M[:3, :3].T + M[:3, 3], ev, m

def bind_rig_keypoints(me, rig):
    """Run once per loaded horse, in the rest pose. Creates the skin vertex groups kp_<name> on the mesh and returns the binding:
    name -> dict(kind='bone'|'surf'|'hair', bone=..., verts=[...], weights=[...], reach=marker radius in rig units)."""
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
    m = me.data; u = 1.0 / rig.scale.x                       # metres -> rig units (the rig object is scaled)
    co = [v.co.copy() for v in m.vertices]                   # rest pose, mesh space == armature space
    bvh = BVHTree.FromPolygons(co, [tuple(p.vertices) for p in m.polygons])
    slot = {}                                                # material name without the .001 suffix of a second copy -> slot
    for i, sl in enumerate(me.material_slots):
        if sl.material:
            nm = sl.material.name; slot.setdefault(nm[:-4] if nm[-4:-3] == "." and nm[-3:].isdigit() else nm, i)
    vmat = [set() for _ in co]
    for p in m.polygons:
        for vi in p.vertices: vmat[vi].add(p.material_index)
    inner = {slot.get("horse_gums"), slot.get("horse_teeth"), slot.get("horse.eyes")}
    skin = [i for i, s in enumerate(vmat) if s and not s <= inner]          # outer surface: no mouth interior, no eyeball under the cornea
    kd = KDTree(len(skin))
    for i in skin: kd.insert(co[i], i)
    kd.balance()
    head = lambda n: rig.data.bones[n].head_local.copy()
    def normal_at(p):                                        # outward skin normal at a surface point
        _l, n, _i, _d = bvh.find_nearest(p); return n.normalized()
    from mathutils.interpolate import poly_3d_calc
    def near(p):                                             # bind a point to the face under it: (4 vertex indices, 4 weights)
        loc, _n, fi, _d = bvh.find_nearest(p); vs = list(m.polygons[fi].vertices)
        if len(vs) > 4: vs = sorted(vs, key=lambda i: (co[i] - loc).length)[:3]
        w = list(poly_3d_calc([co[i] for i in vs], loc))
        while len(vs) < 4: vs.append(vs[0]); w.append(0.0)
        return vs, w
    def drop(x, y):                                          # skin point straight below (x, y): top of the back, poll, dock
        return bvh.ray_cast(Vector((x, y, 10)), Vector((0, 0, -1)))[0]
    B = {}
    for k, bone in RIG_JOINTS.items(): B[k] = dict(kind="bone", bone=bone, c=head(bone))
    S = {}; eye_out = {}
    cor = slot.get("horse_cornea")
    for s, g in (("l", 1), ("r", -1)):                       # +X is the horse's left (it faces -Y)
        ev = [i for i, mm in enumerate(vmat) if cor in mm and co[i].x * g > 0]
        ec = sum((co[i] for i in ev), Vector()) / len(ev)                    # centre of the eyeball (the cornea mesh is a full sphere)
        hits = []                                                            # the part of it that shows between the eyelids
        for d in _DIRS_FINE:
            if d.x * g < 0.45: continue
            hp, _n, fi, _d = bvh.ray_cast(ec + d * 0.3 * u, -d)
            if hp is not None and m.polygons[fi].material_index == cor: hits.append(hp)
        pe = sum(hits, Vector()) / len(hits) if hits else ec + Vector((g * 0.02 * u, 0, 0))
        pe = bvh.ray_cast(pe + (pe - ec).normalized() * 0.3 * u, ec - pe)[0] or pe      # back onto the surface
        S[s + "_eye"] = (pe, *near(pe)); eye_out[s + "_eye"] = (pe - ec).normalized()   # centre of the visible eye
        vg = me.vertex_groups["DEF-ear.%s.001" % s.upper()].index; eb = rig.data.bones["DEF-ear.%s.001" % s.upper()]
        d = (eb.tail_local - eb.head_local).normalized()
        tipv = max((v.index for v in m.vertices if any(gr.group == vg and gr.weight > 0.5 for gr in v.groups)),
                   key=lambda i: (co[i] - eb.head_local).dot(d))
        S[s + "_ear"] = (co[tipv], *near(co[tipv]))                          # tip of the ear
        hoof = slot.get("horse_hooves")                                      # coronet = upper edge of the hoof material
        for leg, hb in ((s + "_front_hoof", "DEF-f_hoof." + s.upper()), (s + "_hind_hoof", "DEF-r_hoof." + s.upper())):
            hp = head(hb)
            edge = [i for i, mm in enumerate(vmat) if hoof in mm and len(mm) > 1 and (co[i] - hp).length < 0.25 * u]
            front = sorted(edge, key=lambda i: co[i].y)[:3]                  # most forward part of the coronet
            pf = bvh.find_nearest(sum((co[i] for i in front), Vector()) / 3)[0]   # on the surface, not on the chord between them
            S[leg] = (pf, *near(pf))
    nz = (head("DEF-nose.L").z + head("DEF-nose.R").z) / 2                   # between the nostrils, front of the muzzle
    p = bvh.ray_cast(Vector((0, -10, nz)), Vector((0, 1, 0)))[0]; S["nose"] = (p, *near(p))
    p = drop(0, (head("DEF-ear.L").y + head("DEF-ear.R").y) / 2); S["neck"] = (p, *near(p))       # poll, between the ear bases
    p = drop(0, head("DEF-tail.001").y); S["tail_base"] = (p, *near(p))                           # top of the dock root
    p = drop(0, head("DEF-shoulder.L").y); S["withers"] = (p, *near(p))                           # above the tops of the shoulder blades
    p = drop(0, rig.data.bones["DEF-pelvis.L"].tail_local.y); S["croup"] = (p, *near(p))          # top of the rump between the hip points
    if KPT_EXTRA_ON: _bind_extra(B, S, m, co, bvh, vmat, slot, u, rig, head, near, drop)            # S37 extra points (K3)
    for k, (c, verts, w) in S.items(): B[k] = dict(kind="surf", c=c, verts=verts, weights=w)
    B["tail_tip"] = dict(kind="hair", c=None)
    for k, b in B.items():                                   # skin groups (stored as real vertex groups on the mesh)
        if b["kind"] == "hair": b["reach"] = 0.02 * u; continue
        dmin = kd.find(b["c"])[2]
        jk = b["kind"] in ("bone", "bonept", "skinmid")      # joint-like (inside the body); only "bone" among the 22
        R = dmin + GROUP_MARGIN * u if jk else GROUP_SURF_R * u
        # radius of the marker sphere: a joint's must just break through the skin around it, a surface point's is fixed
        b["reach"] = max(dmin + 0.012 * u, 0.015 * u) if jk else 0.015 * u
        grp = [i for _c, i, _d in kd.find_range(b["c"], R)]
        while len(grp) < GROUP_MIN_VERTS and R < GROUP_MAX_R * u:            # coarse mesh (back, rump): widen a little
            R += 0.005 * u; grp = [i for _c, i, _d in kd.find_range(b["c"], R)]
        b["radius"] = R / u
        # sample points whose visibility is tested, each bound to mesh vertices so that it follows the pose
        inR = set(grp); surf = b["kind"] == "surf" and "_ear" not in k
        n = (eye_out.get(k) or normal_at(b["c"])) if surf else None
        def exposed(loc):                                    # towards the outside: not inside a nostril, not under an eyelid
            if n is None: return True                        # (normals may be flipped on some parts: try both directions)
            for d in (n, -n):
                h = bvh.ray_cast(loc + d * 0.3 * u, -d)[0]
                if h is not None and (h - loc).length <= 0.003 * u: return True
            return False
        # "group": the vertices of the group, plus face centres and edge midpoints where the mesh is coarse
        wide = [((i, i, i, i), (1.0, 0.0, 0.0, 0.0)) for i in grp if exposed(co[i])]
        if len(grp) < 40:
            for pl in m.polygons:
                vs = tuple(pl.vertices)
                if not inR.intersection(vs) or pl.material_index in inner: continue
                pc = sum((co[i] for i in vs), Vector()) / len(vs)
                if (pc - b["c"]).length <= R and len(vs) == 4 and exposed(pc): wide.append((vs, (0.25, 0.25, 0.25, 0.25)))
                for a_, b_ in zip(vs, vs[1:] + vs[:1]):
                    mid = (co[a_] + co[b_]) / 2
                    if a_ < b_ and (mid - b["c"]).length <= R and exposed(mid): wide.append(((a_, b_, b_, b_), (0.5, 0.5, 0.0, 0.0)))
        if len(wide) < 4: wide = [((i, i, i, i), (1.0, 0.0, 0.0, 0.0)) for i in grp]
        core = wide
        if surf:   # "core": the skin right at a surface point (a disc of CORE_R), sampled evenly whatever the mesh density
            t1 = n.orthogonal().normalized(); t2 = n.cross(t1)
            cand = [b["c"]] + [b["c"] + (t1 * math.cos(a_) + t2 * math.sin(a_)) * (CORE_R * u * f_)
                               for f_ in (1 / 3, 2 / 3, 1.0) for a_ in [math.pi * j / 4 for j in range(8)]]
            core = []
            for q in cand:
                loc, _n, fi, _d = bvh.find_nearest(q)
                if m.polygons[fi].material_index not in inner and exposed(loc): core.append(near(loc))
            if len(core) < 4: core = [near(q) for q in cand]
        for tag, smp in (("w", wide), ("c", core)):
            b[tag + "i"] = np.array([t[0] for t in smp]); b[tag + "w"] = np.array([t[1] for t in smp], dtype=np.float64)
        b["inner"] = [i for _c, i, _d in kd.find_range(b["c"], 0.08 * u)]   # skin around the point: its centroid lies inside the body
        vg = me.vertex_groups.get(VG_PREFIX + k) or me.vertex_groups.new(name=VG_PREFIX + k)
        vg.add(grp, 1.0, 'REPLACE'); b["group"] = grp; b["dmin"] = dmin / u
    return B

# ---------------------------------------------------------------- S37 extra points (K3; definitions: research/10_keypoint_schema.md section 10)
# The 22 NOCTALO points are unchanged: the extras get their own binding entries, are returned apart from K (INFO[name]["K_extra"])
# and are labelled by label_extra(), so every frame's S22 label stays exactly what it was (checked by scripts/k3/repose_s37.py).
KPT_EXTRA = ["neck_base", "l_elbow", "r_elbow", "l_tuber_coxae", "r_tuber_coxae", "l_hind_fetlock", "r_hind_fetlock",
             "l_front_fetlock", "r_front_fetlock", "l_ischium", "r_ischium", "l_hind_heel", "r_hind_heel", "throat", "mid_back"]
KPT37 = KPT + KPT_EXTRA
KPT_EXTRA_ON = os.environ.get("NOCTA_KPT37", "1") == "1"
RIG_JOINTS_EXTRA = {"l_front_fetlock": "DEF-f_toe.L", "r_front_fetlock": "DEF-f_toe.R",   # cannon / pastern joints (fetlock)
                    "l_hind_fetlock": "DEF-r_toe.L", "r_hind_fetlock": "DEF-r_toe.R"}
OLECRANON_FRAC = 0.45     # point of the elbow: this share of the way from the elbow joint centre to the caudal skin (about 6 cm behind the joint)
ISCHIUM_X = 0.11          # rig units (about 9.5 cm): half the distance between the two points of the buttock

def _bind_extra(B, S, m, co, bvh, vmat, slot, u, rig, head, near, drop):
    """Rest-pose binding of the 15 extra points. Kinds: 'bone' = joint centre (bone head), 'bonept' = fixed point in a bone's frame
    (moves rigidly with that bone), 'skinmid' = midpoint of two skin points (follows the skin, visibility like a joint), and surface
    points added to S (bound to the face under them, visibility by the surface probe)."""
    for k, bone in RIG_JOINTS_EXTRA.items(): B[k] = dict(kind="bone", bone=bone, c=head(bone))
    for s in ("l", "r"):
        S_ = s.upper(); g = 1 if s == "l" else -1
        # elbow (olecranon): behind the elbow joint (head of the forearm bone), moves with the forearm (the olecranon is part of the ulna)
        bn = "DEF-forearm." + S_; c = head(bn); hit = bvh.ray_cast(c, Vector((0, 1, 0)))[0]
        p = c + (hit - c) * OLECRANON_FRAC if hit is not None and (hit - c).length < 0.25 * u else c + Vector((0, 0.06 * u, 0))
        B[s + "_elbow"] = dict(kind="bonept", bone=bn, c=p, off=rig.data.bones[bn].matrix_local.inverted() @ p)
        # tuber coxae: the skin over the tail of the pelvis bone (dorsolateral end of the ilium wing), level with the croup point
        p = bvh.find_nearest(rig.data.bones["DEF-pelvis." + S_].tail_local)[0]; S[s + "_tuber_coxae"] = (p, *near(p))
        # ischium (point of the buttock): the most caudal skin point at ISCHIUM_X from the midline, below the dock
        best = None
        for z in np.arange(1.25, 1.75, 0.005):
            h = bvh.ray_cast(Vector((g * ISCHIUM_X, 10, z)), Vector((0, -1, 0)))[0]
            if h is not None and (best is None or h.y > best.y): best = h
        S[s + "_ischium"] = (best, *near(best))
        # hind heel bulb: the most caudal part of the coronet of the hind hoof
        hoof = slot.get("horse_hooves"); hp = head("DEF-r_hoof." + S_)
        edge = [i for i, mm in enumerate(vmat) if hoof in mm and len(mm) > 1 and (co[i] - hp).length < 0.25 * u]
        back = sorted(edge, key=lambda i: -co[i].y)[:3]
        p = bvh.find_nearest(sum((co[i] for i in back), Vector()) / 3)[0]; S[s + "_hind_heel"] = (p, *near(p))
    # neck base: middle of the neck cross-section perpendicular to the neck axis through the neck root (head of DEF-neck.001),
    # i.e. halfway between the crest and the lower neck contour, just cranial to the scapula
    a = rig.data.bones["DEF-neck.001"]; c = a.head_local.copy(); ax = (a.tail_local - a.head_local).normalized(); pv = Vector((0, ax.z, -ax.y))
    pa, pb = bvh.ray_cast(c, pv)[0], bvh.ray_cast(c, -pv)[0]
    (va, wa), (vb, wb) = near(pa), near(pb)
    B["neck_base"] = dict(kind="skinmid", c=(pa + pb) / 2, verts=va + vb, weights=[w / 2 for w in wa] + [w / 2 for w in wb])
    # throat (throatlatch): highest point of the ventral midline contour between the jaw and the neck (the concave angle)
    best = None
    for y in np.arange(-1.55, -1.05, 0.005):
        h = bvh.ray_cast(Vector((0, y, 1.3)), Vector((0, 0, 1)))[0]
        if h is not None and h.z < 2.0 and (best is None or h.z > best.z): best = h
    S["throat"] = (best, *near(best))
    # mid back: lowest point of the dorsal midline between the withers and the croup
    y0, y1 = head("DEF-shoulder.L").y, rig.data.bones["DEF-pelvis.L"].tail_local.y
    best = min((drop(0, y) for y in np.linspace(y0, y1, 120)), key=lambda p: p.z if p is not None else 1e9)
    S["mid_back"] = (best, *near(best))

def rig_hair(me, dg, system, every=1, steps=(1.0,), with_ids=False):
    """World coordinates of hair strands of one particle system on the posed mesh, sampled at the given fractions of the
    strand length (1.0 = tip). Returns an Nx3 array. Needs the particle modifier to be enabled for the viewport."""
    ev = me.evaluated_get(dg); ps = ev.particle_systems[system]; S = 2 ** ps.settings.display_step
    n = len(ps.particles) + len(ps.child_particles)          # parents, then the interpolated children that are actually rendered
    pts = [ps.co_hair(ev, particle_no=i, step=max(1, round(S * f))) for i in range(0, n, every) for f in steps]
    a = np.array(pts); ok = np.abs(a).sum(axis=1) > 1e-9
    if with_ids: return a[ok], (np.arange(len(a)) // len(steps))[ok]
    return a[ok]

def rig_keypoints(name, dg=None):
    """World positions of the 22 points for the current pose, plus the skin sample points of every visibility group."""
    inf = INFO[name]; me = bpy.data.objects[name]; rig = bpy.data.objects[inf["rig"]]; B = inf["bind"]
    dg = dg or bpy.context.evaluated_depsgraph_get(); co, ev, m = _eval_mesh(me, dg); ev.to_mesh_clear()
    re = rig.evaluated_get(dg); K = {}; G = {}; C = {}; inf["core"] = C
    for k, b in B.items():
        if b["kind"] == "bone": K[k] = re.matrix_world @ re.pose.bones[b["bone"]].head
        elif b["kind"] in ("surf", "skinmid"): K[k] = Vector(np.average(co[b["verts"]], axis=0, weights=b["weights"]))
        elif b["kind"] == "bonept": K[k] = re.matrix_world @ (re.pose.bones[b["bone"]].matrix @ b["off"])
        if "inner" in b: inf.setdefault("inner_c", {})[k] = co[b["inner"]].mean(axis=0)
        if "wi" in b:
            G[k] = (co[b["wi"]] * b["ww"][:, :, None]).sum(axis=1); C[k] = (co[b["ci"]] * b["cw"][:, :, None]).sum(axis=1)
    H = inf.get("hair")
    tips = H.tail_tips() if H else rig_hair(me, dg, "horse.tail")
    base = np.array(K["tail_base"]); d = np.linalg.norm(tips - base, axis=1)
    far = tips[d >= np.quantile(d, 0.90)]                    # the longest tenth of the strands = lower end of the tail
    tip = np.median(far, axis=0); K["tail_tip"] = Vector(tip)
    g = tips[np.linalg.norm(tips - tip, axis=1) < 0.06 * inf["scale"]]
    G["tail_tip"] = C["tail_tip"] = g[:: max(1, len(g) // 60)] if len(g) else tip[None]
    inf["K_extra"] = {k: K.pop(k) for k in KPT_EXTRA if k in K}   # S37 extras live apart: K keeps exactly the 22 points
    fr = (0.2, 0.4, 0.6, 0.8, 1.0)                           # hair samples for the box (the mesh vertices do not include hair)
    if H:
        inf["hair_pts"] = H.box_points(); inf["hair_dense"], inf["hair_ids"] = H.dense_points(); return K, G
    inf["hair_pts"] = np.concatenate([rig_hair(me, dg, "horse.tail", 3, fr), rig_hair(me, dg, "mane", 1, fr)])
    dn = tuple((i + 1) / 12 for i in range(12))              # dense samples: the hair as an occluder (ray casts do not hit hair)
    (ta, ti), (ma, mi) = rig_hair(me, dg, "horse.tail", 1, dn, True), rig_hair(me, dg, "mane", 1, dn, True)
    inf["hair_dense"] = np.concatenate([ta, ma]); inf["hair_ids"] = np.concatenate([ti, mi + 100000])
    return K, G

def _rot(rig, bone, rx=0.0, ry=0.0, rz=0.0):
    """Rotate an FK control by angles in degrees about the rig's X / Y / Z axes as they lie in the rest pose (the horse faces -Y,
    +X is its left, Z is up), relative to its parent. +rx lowers a part that points forward and swings a hanging leg segment back."""
    pb = rig.pose.bones[bone]; R = pb.bone.matrix_local.to_3x3()
    Rw = Matrix.Rotation(math.radians(rz), 3, 'Z') @ Matrix.Rotation(math.radians(ry), 3, 'Y') @ Matrix.Rotation(math.radians(rx), 3, 'X')
    q = (R.inverted() @ Rw @ R).to_quaternion()
    if pb.rotation_mode == 'QUATERNION': pb.rotation_quaternion = q
    else: pb.rotation_euler = q.to_euler(pb.rotation_mode)

FRONT_LEG = ("upper_arm_fk", "forearm_fk", "forefoot_fk", "f_toe_fk")     # shoulder joint, elbow, carpus, fetlock
HIND_LEG = ("thigh_fk", "lower_leg_fk", "hind_foot_fk", "r_toe_fk")        # hip, stifle, hock, fetlock

def leg_pose(front=(0, 0, 0, 0), hind=(0, 0, 0, 0), sides="LR"):
    """Pose fragment: flexion angles (degrees about the rig X axis) down a front and a hind leg, for the given sides."""
    P = {}
    for s_ in sides:
        for b, a in zip(FRONT_LEG, front): P[f"{b}.{s_}"] = (a, 0, 0)
        for b, a in zip(HIND_LEG, hind): P[f"{b}.{s_}"] = (a, 0, 0)
    return P

def pose_dict(kind, rng=random):
    """One of the five still poses as a pose dictionary: control bone -> (rx, ry, rz) in degrees (see _rot), plus
    "_roll" (degrees about the long axis: lying on a side) and "_belly" (1 = the body rests on its belly, legs folded under)."""
    u = rng.uniform; P = {"_roll": 0.0, "_belly": 0.0}
    def legs(front, hind):                                   # per side: (upper arm, forearm, cannon, toe), (thigh, gaskin, cannon, toe)
        for s_ in "LR":
            j = u(-1, 1)
            for b, a in zip(FRONT_LEG, front): P[f"{b}.{s_}"] = (a[0] + j * a[1], 0, 0)
            j = u(-1, 1)
            for b, a in zip(HIND_LEG, hind): P[f"{b}.{s_}"] = (a[0] + j * a[1], 0, 0)
    if kind == "standing":
        P["neck"] = (u(-12, 28), 0, u(-18, 18)); P["head"] = (u(-12, 22), 0, u(-12, 12))
        legs(((0, 4), (0, 0), (0, 0), (0, 0)), ((0, 4), (0, 0), (0, 0), (0, 0)))
        P["tail_master.001"] = (0, 0, u(-6, 6))
    elif kind == "eating":                                   # head down to the floor, one foreleg forward
        P["spine_fk.006"] = (u(30, 36), 0, 0); P["neck"] = (u(84, 96), 0, u(-10, 10)); P["head"] = (u(25, 42), 0, 0)
        f = rng.choice([-1, 1])
        P["upper_arm_fk.L"] = (-9 * f + u(-3, 3), 0, 0); P["upper_arm_fk.R"] = (9 * f + u(-3, 3), 0, 0)
        for s_ in "LR": P[f"thigh_fk.{s_}"] = (u(-4, 4), 0, 0)
    elif kind == "sternal":                                  # on the chest, legs folded under the body
        legs(((-5, 4), (-88, 5), (168, 5), (40, 5)), ((-78, 4), (118, 5), (-128, 5), (30, 5)))
        P["torso"] = (0, u(-10, 10), 0); P["neck"] = (u(-5, 30), 0, u(-25, 25)); P["head"] = (u(-5, 30), 0, u(-10, 10))
        P["tail_master.001"] = (u(9, 14), 0, 0)              # tail laid out behind instead of hanging through the floor
        P["_belly"] = 1.0
    else:                                                    # flat on a side, legs stretched out and slightly bent
        P["_roll"] = -90.0 if kind == "lateral_r" else 90.0
        legs(((-14, 8), (-10, 6), (22, 10), (15, 5)), ((-10, 8), (14, 6), (-12, 8), (15, 5)))
        P["neck"] = (u(15, 40), 0, 0); P["head"] = (u(-10, 15), 0, 0)
    return P

POSE_BONES = [f"{b}.{s_}" for b in FRONT_LEG + HIND_LEG for s_ in "LR"] + ["torso", "chest", "hips", "spine_fk.005", "spine_fk.006", "neck", "head",
              "tail_master.001", "jaw", "ear.L", "ear.R"]

def apply_pose(rig, P):
    """Set the FK controls from a pose dictionary; controls it does not mention go back to rest.
    "_ik": True switches the legs to IK (the model's own gaits are animated on the IK controls)."""
    for b in POSE_BONES: _rot(rig, b, *P.get(b, (0, 0, 0)))
    fk = 0.0 if P.get("_ik") else 1.0
    for n in ("upper_arm_parent.L", "upper_arm_parent.R", "thigh_parent.L", "thigh_parent.R"):
        if rig.pose.bones[n]["IK_FK"] != fk: rig.pose.bones[n]["IK_FK"] = fk; rig.update_tag()
        if P.get("_ik") and LEGFIX and rig.pose.bones[n]["IK_Stretch"] != 0.0: rig.pose.bones[n]["IK_Stretch"] = 0.0; rig.update_tag()

def blend_pose(A, B, w):
    """Pose between two pose dictionaries (w = 0 gives A, w = 1 gives B); a missing control counts as rest."""
    P = {}
    for k in set(A) | set(B):
        a, b = A.get(k, 0.0 if k[0] == "_" else (0, 0, 0)), B.get(k, 0.0 if k[0] == "_" else (0, 0, 0))
        P[k] = a + (b - a) * w if k[0] == "_" else tuple(x + (y - x) * w for x, y in zip(a, b))
    return P

def key_pose(keys, t):
    """Keyframe animation: keys = [(time 0..1, pose dictionary), ...] in time order; eased interpolation between neighbours."""
    if t <= keys[0][0]: return dict(keys[0][1])
    for (t0, A), (t1, B) in zip(keys, keys[1:]):
        if t <= t1:
            w = (t - t0) / (t1 - t0); return blend_pose(A, B, w * w * (3 - 2 * w))
    return dict(keys[-1][1])

_IMG_MEAN = {}
def _rig_materials(me, name, coat, rug):
    """Solid coat colour (the asset's own material is a random piebald pattern), hair colour, optional rug painted on the trunk."""
    c_coat, c_hair, _c_hoof = COATS[coat]
    body = me.material_slots[0].material; nt = body.node_tree; bsdf = nt.nodes.get("Principled BSDF")
    img = next((i for i in bpy.data.images if i.name.startswith("horse_body Base Color")), None)
    mix = nt.nodes.new("ShaderNodeMixRGB"); mix.blend_type = 'MULTIPLY'; mix.inputs[0].default_value = 1.0
    mix.inputs[1].default_value = (*c_coat, 1); mix.inputs[2].default_value = (1, 1, 1, 1)
    if img is not None:                                      # keep the painted shading of the original texture as grey detail
        if img.name not in _IMG_MEAN:
            px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32); img.pixels.foreach_get(px)
            _IMG_MEAN[img.name] = float(px.reshape(-1, 4)[:, :3].mean()) or 1.0
        tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img; bw = nt.nodes.new("ShaderNodeRGBToBW")
        gain = nt.nodes.new("ShaderNodeMath"); gain.operation = 'MULTIPLY'; gain.inputs[1].default_value = 1.0 / _IMG_MEAN[img.name]
        gain.use_clamp = False
        nt.links.new(tex.outputs[0], bw.inputs[0]); nt.links.new(bw.outputs[0], gain.inputs[0]); nt.links.new(gain.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], bsdf.inputs["Base Color"])
    for i, sl in enumerate(me.material_slots):
        if sl.material and sl.material.name.startswith("horse.hair"): sl.material = mat(name + "_hair", c_hair, 0.6)
    if rug is not None:                                      # the rug is the trunk skin with another material: it follows every pose
        m = me.data; ri = len(m.materials)
        if isinstance(rug, dict): import variety; m.materials.append(variety.rug_material(name, rug))
        else: m.materials.append(mat(name + "_rugm", rug, 0.85))
        rd = rug if isinstance(rug, dict) else {}; bottom = rd.get("bottom", RUG_BOTTOM)
        trunk = {me.vertex_groups[g].index for g in ("DEF-spine.001", "DEF-spine.002", "DEF-spine.003", "DEF-spine.004", "DEF-spine.005",
                 "DEF-spine.006", "DEF-chest", "DEF-breast.L", "DEF-breast.R", "DEF-pelvis.L", "DEF-pelvis.R", "DEF-shoulder.L",
                 "DEF-shoulder.R", "DEF-thigh.L", "DEF-thigh.R", "DEF-upper_arm.L", "DEF-upper_arm.R")}
        neck = {me.vertex_groups[g].index for g in ("DEF-neck.001", "DEF-neck.002", "DEF-neck.003", "DEF-neck.004")}
        tailg = {gg.index for gg in me.vertex_groups if gg.name.startswith("DEF-tail")}
        ok = [False] * len(m.vertices)
        for v in m.vertices:
            w = sum(g.weight for g in v.groups if g.group in trunk); wn = sum(g.weight for g in v.groups if g.group in neck)
            wt = sum(g.weight for g in v.groups if g.group in tailg)
            ok[v.index] = (w + (wn if rd.get("neck") else 0)) > 0.6 and (wn < 0.25 or rd.get("neck")) and wt < 0.1 and v.co.z > bottom and \
                          (rd.get("y0") is None or v.co.y > rd["y0"])
        for pl in m.polygons:
            if pl.material_index == 0 and all(ok[i] for i in pl.vertices): pl.material_index = ri

RUG_BOTTOM = 1.0         # rig units: the rug hangs down to about the elbow / stifle line
RIG_CENTRE_Y = 0.41      # rig units: middle of the trunk, so that the horse turns about its own centre
RIG_AXIS_Z = 1.45        # rig units: height of the long axis the horse rolls about when it lies on a side

def build_horse_rig(name, scale=1.0, coat="bay", rug=None, look=None):
    """Load the rigged horse, bind the keypoints (rest pose), set coat and rug. It still has to be posed: pose_horse_rig()."""
    me, rig = load_rig_horse(name)
    bind = bind_rig_keypoints(me, rig)                       # rest pose: keypoint anchors + skin vertex groups kp_*
    _rig_materials(me, name, coat if coat in COATS else "bay", rug)      # a look from coats.py names its own coat (look["coat"])
    tg = {me.vertex_groups[n].index for n in ("DEF-chest", "DEF-spine.003", "DEF-spine.004", "DEF-spine.005")}
    trunk = [v.index for v in me.data.vertices if sum(g.weight for g in v.groups if g.group in tg) > 0.5]
    INFO[name] = dict(model="rig", parts={name}, scale=scale, rig=rig.name, bind=bind, trunk=trunk, s0=rig.scale.x * scale,
                      actions=getattr(load_rig_horse, "actions", {}).get(name, {}), aniso=(1.0, 1.0, 1.0))
    if look:                                                 # build, markings, hair length (variety.py)
        import variety; variety.apply_look(me, rig, name, coat, look); INFO[name]["aniso"] = tuple(look.get("aniso", (1, 1, 1)))
        if LEGFIX and INFO[name]["aniso"] != (1.0, 1.0, 1.0):   # v0.11m2: a non-uniform object scale breaks the rig's world-space constraints
            a_ = INFO[name]["aniso"]; g_ = (a_[0] * a_[1] * a_[2]) ** (1 / 3)   # (Stretch To / Copy Scale): the hind cannon changes length by
            INFO[name]["s0"] *= g_; INFO[name]["aniso_build"] = a_; INFO[name]["aniso"] = (1.0, 1.0, 1.0)   # 1-5 % even at rest. Keep the
            look["aniso_applied"] = [1.0, 1.0, 1.0]; look["scale_aniso_mean"] = round(g_, 4)               # build's volume as a uniform scale.
    WALK_STEP[name] = action_speed(name, "horse.walk") * rig.scale.x
    if HAIR_MODE == "curves":                                # strands as curves (fur.py): after the look has set length, density and style of the particle hair
        import fur, coats
        INFO[name]["hair"] = fur.Hair(name, me, rig, look or {"coat": coat, "legs": {k: "none" for k in coats.LEGS}, "seed": 1}, ir=coats.IR)
        INFO[name]["hair_objs"] = {o.name for o in INFO[name]["hair"].objs}
    return name

def pose_horse_rig(name, P, loc, yaw, overlay=None, prev=None):
    """Pose and place an already built horse. P: pose dictionary; overlay: optional (model action name, frame) added on top.
    Can be called again and again for the frames of a clip. Returns K (world positions of the 22 points)."""
    inf = INFO[name]; me = bpy.data.objects[name]; rig = bpy.data.objects[inf["rig"]]; scale = inf["scale"]
    for pb, prop, i, v in inf.pop("dirty", ()): getattr(pb, prop)[i] = v      # undo what the previous overlay changed
    apply_pose(rig, P)
    for ov in (overlay if isinstance(overlay, list) else [overlay] if overlay else []): apply_action(name, *ov)
    roll = P.get("_roll", 0.0); belly = P.get("_belly", 0.0)
    fwd = P.get("_fwd", 0.0) * scale; loc = (loc[0] + fwd * math.cos(yaw), loc[1] + fwd * math.sin(yaw))   # walked forward
    def place(lift):
        rig.matrix_world = (Matrix.Translation((loc[0], loc[1], lift)) @ Matrix.Rotation(yaw + math.pi / 2, 4, 'Z') @
                            Matrix.Diagonal((inf["s0"] * inf["aniso"][0], inf["s0"] * inf["aniso"][1], inf["s0"] * inf["aniso"][2], 1)) @ Matrix.Translation((0, 0, RIG_AXIS_Z)) @ Matrix.Rotation(math.radians(roll), 4, 'Y') @
                            Matrix.Translation((0, RIG_CENTRE_Y, -RIG_AXIS_Z)))
        bpy.context.view_layer.update()
    place(0.0); co, ev, m = _eval_mesh(me); ev.to_mesh_clear()
    low = -float(np.quantile(co[:, 2], 0.002))               # lowest part of the body on the floor (hooves, or the lower side)
    bel = -float(co[inf["trunk"], 2].min())                  # belly on the floor; the folded legs under it sink into the bedding
    sink = 0.02 * scale * max(belly, min(1.0, abs(roll) / 90.0))   # a lying horse sinks 2 cm into the bedding
    place(low + (bel - low) * belly - sink)
    H = inf.get("hair")
    if H:
        Mc = bone_mats_of(name); Mp = None
        if prev is not None:                                 # strands trail the motion: pose of LAG_DT earlier (P_prev, overlay_prev), same placement
            for pb, prop, i, v in inf.pop("dirty", ()): getattr(pb, prop)[i] = v
            apply_pose(rig, prev[0])
            for ov in (prev[1] if isinstance(prev[1], list) else [prev[1]] if prev[1] else []): apply_action(name, *ov)
            bpy.context.view_layer.update(); Mp = bone_mats_of(name)
            for pb, prop, i, v in inf.pop("dirty", ()): getattr(pb, prop)[i] = v
            apply_pose(rig, P)
            for ov in (overlay if isinstance(overlay, list) else [overlay] if overlay else []): apply_action(name, *ov)
            bpy.context.view_layer.update()
        H.update(Mc, Mp)
    K, G = rig_keypoints(name)
    co, ev, m = _eval_mesh(me); ev.to_mesh_clear(); inf["groups"] = G
    pts = np.concatenate([co[:, :2], inf["hair_pts"][:, :2]])
    inf["extent"] = float(np.abs(pts).max()) + 0.02
    inf["xy"] = pts                                          # all body and hair points in the floor plane (stalls.py tests them against a polygon)
    return K

def bone_mats_of(name):
    import fur; inf = INFO[name]; return fur.bone_mats(bpy.data.objects[name], bpy.data.objects[inf["rig"]], inf["hair"].bones)

def _fcurves(act):
    try: return list(act.fcurves)
    except AttributeError: return [fc for layer in act.layers for strip in layer.strips for cb in strip.channelbags for fc in cb.fcurves]

def apply_action(name, action, frame, mode="add"):
    """Put one of the model's own animations on the rig. mode "add": every channel is added to the current pose as the
    difference between its value at the frame and at the action's first frame (head shake, tail flick on top of any pose).
    mode "set": the channels are set to the action's values (the gaits, which define the whole leg pose)."""
    inf = INFO[name]; rig = bpy.data.objects[inf["rig"]]; act = inf["actions"][action]; f0 = act.frame_range[0]
    dirty = inf.setdefault("dirty", [])
    for fc in _fcurves(act):
        if 'pose.bones["' not in fc.data_path: continue
        pb = rig.pose.bones.get(fc.data_path.split('"')[1]); prop = fc.data_path.rsplit(".", 1)[-1]
        if pb is None or prop not in ("location", "rotation_euler", "rotation_quaternion", "scale"): continue
        if pb.name in ("neck", "head", "tail_master.001") and mode == "set": continue      # those stay with the pose dictionary
        i = fc.array_index; rest = (1.0 if (prop == "scale" or (prop == "rotation_quaternion" and i == 0)) else 0.0)
        if pb.name not in POSE_BONES: dirty.append((pb, prop, i, rest))
        if mode == "set": getattr(pb, prop)[i] = fc.evaluate(f0 + frame)
        else:
            d = fc.evaluate(f0 + frame) - fc.evaluate(f0)
            if abs(d) > 1e-7: getattr(pb, prop)[i] += d

def action_speed(name, action, bone="forefoot_ik.L"):
    """Forward speed (rig units per action frame) that keeps a planted hoof still: how fast the IK target moves back in stance."""
    act = INFO[name]["actions"][action]; f0, f1 = act.frame_range
    fc = next(f for f in _fcurves(act) if f.data_path == 'pose.bones["%s"].location' % bone and f.array_index == 1)
    d = [fc.evaluate(f + 0.5) - fc.evaluate(f - 0.5) for f in np.arange(f0, f1, 0.5)]
    back = [x for x in d if x > 0.3 * max(d)]                # the horse faces -Y: in stance the hoof target moves towards +Y
    return float(np.median(back))

def make_horse_rig(name, kind, loc, yaw, scale=1.0, coat="bay", rug=None, rng=random, look=None):
    """Rigged horse from assets/horse-rigged.blend. Same contract as the procedural one: returns (name, K) and fills INFO[name].
    yaw = 0 faces +X. The pose kinds are the same five: standing, eating, sternal, lateral_l, lateral_r."""
    build_horse_rig(name, scale=scale, coat=coat, rug=rug, look=look)
    INFO[name]["pose"] = kind
    return name, pose_horse_rig(name, pose_dict(kind, rng), loc, yaw)

# ---------------------------------------------------------------- clips: poses over time (spec section 6)
ACTION_FPS = 24.0         # frame rate the model's own animations were made for
P_STAND = {"neck": (8, 0, 0)}
P_STERNAL = {**leg_pose((-5, -88, 168, 40), (-78, 118, -128, 30)), "neck": (10, 0, 0), "head": (10, 0, 0),
             "tail_master.001": (11, 0, 0), "_belly": 1.0}
def P_LATERAL(side):      # side: "l" or "r" = the side the horse lies on
    return {**leg_pose((-14, -10, 22, 15), (-10, 14, -12, 15)), "neck": (28, 0, 0), "_roll": 90.0 if side == "l" else -90.0}

def _p2rig(pose, mirrored=False):
    """Rig pose of a poses2 base pose (v0.10: the clips lie in the same anatomically checked poses as the stills)."""
    from poses2 import base_poses as _bp, rig_map as _rm
    d, m = _bp.mirror(*_bp.POSES[pose]) if mirrored else _bp.POSES[pose]
    return _rm.to_rig(d, m)
P_STERNAL_V09, P_LATERAL_V09 = P_STERNAL, P_LATERAL
P_STERNAL = {**_p2rig("lie_chest_legs_tucked"), "neck": (10, 0, 0), "head": (10, 0, 0), "tail_master.001": (11, 0, 0)}
def P_LATERAL(side):      # side: "l" or "r" = the side the horse lies on (the base pose lies on its right side)
    return {**_p2rig("lie_side_flat", mirrored=(side == "l")), "neck": (28, 0, 0)}

def _lie_down(t):
    """Standing -> head down, legs gathered -> on the knees -> hindquarters down -> on the chest."""
    keys = [(0.00, P_STAND),
            (0.22, {**leg_pose((8, 0, 0, 0), (-12, 0, 0, 0)), "spine_fk.006": (15, 0, 0), "neck": (55, 0, 0), "head": (20, 0, 0)}),
            (0.48, {**leg_pose((-5, -60, 150, 40), (-30, 22, -8, 0)), "torso": (18, 0, 0), "spine_fk.006": (10, 0, 0),
                    "neck": (40, 0, 0), "head": (15, 0, 0)}),
            (0.72, {**leg_pose((-5, -88, 168, 40), (-60, 92, -100, 15)), "torso": (8, 0, 0), "neck": (30, 0, 0), "head": (10, 0, 0),
                    "tail_master.001": (6, 0, 0), "_belly": 0.6}),
            (0.90, {**P_STERNAL, "neck": (22, 0, 0)}),
            (1.00, P_STERNAL)]
    return key_pose(keys, t), None

def _lying_lateral(t):
    """Flat on the left side: lifts the head a little, bends the upper hind leg, puts the head back, flicks the tail."""
    base = P_LATERAL("l")
    keys = [(0.00, base),
            (0.35, {**base, "neck": (20, 0, -40), "head": (5, 0, -18), "thigh_fk.R": (-38, 0, 0), "lower_leg_fk.R": (55, 0, 0),
                    "upper_arm_fk.R": (-30, 0, 0), "forearm_fk.R": (-25, 0, 0), "forefoot_fk.R": (50, 0, 0)}),
            (0.55, {**base, "neck": (20, 0, -32), "head": (0, 0, -14), "thigh_fk.R": (-28, 0, 0), "lower_leg_fk.R": (40, 0, 0),
                    "upper_arm_fk.R": (-22, 0, 0), "forearm_fk.R": (-18, 0, 0), "forefoot_fk.R": (38, 0, 0)}),
            (0.80, {**base, "tail_master.001": (0, 0, 10)}),
            (1.00, base)]
    return key_pose(keys, t), None

def _head_shake(t):
    """Standing, the model's own head-shake animation on top."""
    return dict(P_STAND), ("horse.head.shake", t * 34.0)

def _stand(t):
    """Standing quietly: the head drifts a little, an ear turns."""
    w = math.sin(2 * math.pi * t)
    return {"neck": (8 + 4 * w, 0, 6 * w), "head": (3 * w, 0, 4 * math.sin(4 * math.pi * t)), "ear.L": (0, 0, 12 * max(0, w))}, None

P_EAT = {"spine_fk.006": (33, 0, 0), "neck": (90, 0, 0), "head": (34, 0, 0), "upper_arm_fk.L": (-9, 0, 0), "upper_arm_fk.R": (9, 0, 0)}
def _eat(t):
    """Head at the floor, moving from side to side, the jaw working."""
    w = math.sin(2 * math.pi * t); c = math.sin(2 * math.pi * 5 * t)
    return {**P_EAT, "neck": (90 + 3 * abs(c), 0, 9 * w), "head": (34 + 5 * c, 0, 6 * w), "jaw": (6 + 6 * c, 0, 0)}, None

def _drink(t):
    """Head down at a bucket and held still; only a slow swallowing movement of the neck."""
    c = math.sin(2 * math.pi * 3 * t)
    return {"spine_fk.006": (30, 0, 0), "neck": (78 + 1.5 * c, 0, 0), "head": (22 + 1.5 * c, 0, 0)}, None

def _walk(t):
    """The model's own walk cycle (IK legs), one cycle, moving forward at the speed of the planted hooves."""
    f = t * 40.0
    return {"neck": (10 + 3 * math.sin(4 * math.pi * t), 0, 0), "_ik": True, "_walk": f}, ("horse.walk", f % 40.0, "set")

def _lying_sternal(t):
    """On the chest: looks to one side and back."""
    keys = [(0.0, P_STERNAL), (0.4, {**P_STERNAL, "neck": (8, 0, 35), "head": (10, 0, 20)}),
            (0.7, {**P_STERNAL, "neck": (8, 0, 30), "head": (16, 0, 15)}), (1.0, P_STERNAL)]
    return key_pose(keys, t), None

def _roll(t):
    """From the left side over the back to the right side and back again, legs tucked and waving."""
    k = math.sin(2 * math.pi * 3 * t) * 12
    tuck = {**leg_pose((-45 + k, -70, 100, 25), (-55 - k, 80, -70, 20)), "neck": (35, 0, 0), "head": (15, 0, 0)}
    keys = [(0.00, P_LATERAL("l")), (0.18, {**tuck, "_roll": 110.0}), (0.42, {**tuck, "_roll": 215.0}),
            (0.55, {**tuck, "_roll": 255.0}), (0.75, {**tuck, "_roll": 170.0}), (0.90, {**tuck, "_roll": 110.0}), (1.00, P_LATERAL("l"))]
    return key_pose(keys, t), None

def _get_up(t):
    """From the chest: forelegs out in front, the front end rises (sitting), the hind legs push, standing."""
    keys = [(0.00, P_STERNAL),
            (0.20, {**leg_pose((-70, -15, 20, 10), (-78, 118, -128, 30)), "torso": (-6, 0, 0), "neck": (-10, 0, 0), "_belly": 0.9}),
            (0.45, {**leg_pose((-22, 0, 0, 0), (-70, 105, -115, 25)), "torso": (-26, 0, 0), "neck": (5, 0, 0), "head": (15, 0, 0), "_belly": 0.25}),
            (0.70, {**leg_pose((-6, 0, 0, 0), (-38, 40, -22, 5)), "torso": (-9, 0, 0), "neck": (25, 0, 0), "head": (15, 0, 0)}),
            (0.90, {**leg_pose((0, 0, 0, 0), (-8, 8, -4, 0)), "neck": (12, 0, 0)}),
            (1.00, P_STAND)]
    return key_pose(keys, t), None

def _tail_swish(t):
    """Standing, the model's tail flicks: left, right, left."""
    n = min(int(t * 3), 2); f = (t * 3 - n) * 10.0
    return dict(P_STAND), ("horse.tail.flick." + ("left", "right", "left")[n], f)

def _paw(t):
    """Standing, head lowered; the left foreleg reaches forward and scrapes back along the floor, three times."""
    ph = (t * 3) % 1.0; base = {"neck": (30, 0, 0), "head": (15, 0, 0), "spine_fk.006": (8, 0, 0)}
    up = {**base, "upper_arm_fk.L": (-38, 0, 0), "forearm_fk.L": (-28, 0, 0), "forefoot_fk.L": (62, 0, 0), "f_toe_fk.L": (20, 0, 0)}
    reach = {**base, "upper_arm_fk.L": (-34, 0, 0), "forearm_fk.L": (-6, 0, 0), "forefoot_fk.L": (10, 0, 0)}
    back = {**base, "upper_arm_fk.L": (12, 0, 0), "forearm_fk.L": (0, 0, 0), "forefoot_fk.L": (14, 0, 0), "f_toe_fk.L": (25, 0, 0)}
    return key_pose([(0.0, base), (0.3, up), (0.5, reach), (0.8, back), (1.0, base)], ph), None

def _kick(t):
    """Standing: the weight goes onto the forelegs, both hind legs lash out backwards, land."""
    base = {"neck": (20, 0, 0), "head": (10, 0, 0)}
    keys = [(0.00, base),
            (0.30, {**base, **leg_pose((6, 0, 0, 0), (-28, 40, -20, 0)), "torso": (6, 0, 0), "neck": (35, 0, 0)}),
            (0.50, {**base, **leg_pose((14, 0, 0, 0), (38, -18, 12, -10)), "torso": (17, 0, 0), "neck": (40, 0, 0), "tail_master.001": (8, 0, 0)}),
            (0.62, {**base, **leg_pose((14, 0, 0, 0), (48, -24, 16, -15)), "torso": (17, 0, 0), "neck": (38, 0, 0), "tail_master.001": (8, 0, 0)}),
            (0.82, {**base, **leg_pose((5, 0, 0, 0), (-12, 16, -6, 0)), "torso": (5, 0, 0)}),
            (1.00, base)]
    return key_pose(keys, t), None

def _flank_watch(t):
    """Standing: bends the neck round to the left and looks back at its flank, holds, returns."""
    look = {"neck": (38, 0, 118), "head": (30, 0, 158), "spine_fk.006": (8, 0, 38), "spine_fk.005": (0, 0, 18), "chest": (0, 0, 8)}
    return key_pose([(0.0, P_STAND), (0.3, look), (0.7, {**look, "head": (38, 0, 165)}), (1.0, P_STAND)], t), None

CLIPS = {  # name: (duration in seconds, function of t in 0..1 -> (pose dictionary, overlay or None), posture, actions)
    "stand": (3.0, _stand, "standing", []),
    "eat": (4.0, _eat, "standing", ["eating"]),
    "drink": (4.0, _drink, "standing", ["drinking"]),
    "walk": (40 / ACTION_FPS, _walk, "standing", ["walking"]),
    "lie_down": (3.5, _lie_down, "transition", []),
    "lying_sternal": (4.0, _lying_sternal, "lying_sternal", []),
    "lying_lateral": (4.0, _lying_lateral, "lying_lateral", []),
    "roll": (4.5, _roll, "lying_lateral", ["rolling"]),
    "get_up": (3.5, _get_up, "transition", []),
    "head_shake": (34 / ACTION_FPS, _head_shake, "standing", ["head_shaking"]),
    "tail_swish": (30 / ACTION_FPS, _tail_swish, "standing", ["tail_swishing"]),
    "paw": (3.0, _paw, "standing", ["pawing"]),
    "kick": (1.6, _kick, "standing", ["kicking"]),
    "flank_watch": (3.5, _flank_watch, "standing", ["flank_watching"]),
}

def clip_pose(name, clip, t):
    """Pose dictionary and overlay of a clip at time t (seconds). Fills in the forward travel of the walk."""
    dur, fn, _p, _a = CLIPS[clip]; P, ov = fn(min(max(t / dur, 0.0), 1.0))
    if "_walk" in P: P["_fwd"] = (P["_walk"] - 20.0) * WALK_STEP[name]   # centred on the starting place
    return P, ov

WALK_STEP = {}            # horse name -> metres (at scale 1) travelled per frame of the walk action

# ---------------------------------------------------------------- distractors (never labelled)
def make_person(name, loc, yaw, rng=random):
    h = rng.uniform(0.92, 1.08); M = Matrix.Translation((loc[0], loc[1], 0)) @ Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Scale(h, 4)
    legs = [("bone", (0, .10 * g, .06), (.02, .10 * g, .50), .055, .065, 1) for g in (1, -1)] + \
           [("bone", (.02, .10 * g, .50), (0, .08 * g, .92), .065, .09, 1) for g in (1, -1)]
    torso = [("ell", (0, 0, 1.00), (.13, .18, .14)), ("ell", (0, 0, 1.25), (.13, .20, .22)), ("ell", (0, 0, 1.43), (.11, .21, .10))] + \
            [("bone", (0, .22 * g, 1.42), (.05, .26 * g, 1.12), .055, .045, 1) for g in (1, -1)] + \
            [("bone", (.05, .26 * g, 1.12), (.22, .22 * g, .95), .045, .04, 1) for g in (1, -1)]
    head = [("ell", (.01, 0, 1.66), (.10, .085, .12)), ("bone", (0, 0, 1.50), (.01, 0, 1.58), .05, .05, 1)]
    build_organic(name, torso, M, mat(name + "_top", rng.choice([(0.05, 0.06, 0.12), (0.03, 0.03, 0.03), (0.15, 0.2, 0.1), (0.3, 0.05, 0.05)]), 0.9), voxel=0.016)
    build_organic(name + "_legs", legs, M, mat(name + "_legsm", rng.choice([(0.03, 0.04, 0.10), (0.05, 0.05, 0.05), (0.2, 0.17, 0.12)]), 0.9), voxel=0.016)
    build_organic(name + "_head", head, M, mat(name + "_skin", rng.choice([(0.55, 0.38, 0.28), (0.35, 0.22, 0.15), (0.7, 0.52, 0.42)]), 0.6), voxel=0.012)

def make_props(size, rng=random):
    """Bucket on the floor and a feeder on a wall, inside the stall."""
    s = size / 2
    me = bpy.data.meshes.new("bucket"); bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=.13, radius2=.17, depth=.30); bm.to_mesh(me); bm.free()
    b = link(bpy.data.objects.new("bucket", me)); b.data.materials.append(mat("bucket_m", rng.choice([(0.05, 0.1, 0.5), (0.03, 0.03, 0.03), (0.05, 0.3, 0.2)]), 0.4))
    b.location = (rng.choice([-1, 1]) * (s - .3), rng.choice([-1, 1]) * (s - .3), .15)
    box("feeder", (.5, .28, .25), (rng.uniform(-s + .5, s - .5), s - .17, rng.uniform(.9, 1.1)), mat("feeder_m", (0.75, 0.75, 0.72), 0.3))

# ---------------------------------------------------------------- stall-zone mask
def zone_polygon(cam, size, height=WALL_H):
    """Image polygon of the target stall drawn "by the floor and the walls": convex hull of the floor outline and the wall tops.
    Everything outside it is painted over. On a real camera this polygon is drawn by hand once."""
    s = size / 2; pts = []
    ts = [i / 12 for i in range(13)]
    for z in (0.0, height):
        for t in ts:
            for p in ((-s + 2*s*t, -s, z), (-s + 2*s*t, s, z), (-s, -s + 2*s*t, z), (s, -s + 2*s*t, z)):
                uv = project(cam, p)
                if uv: pts.append((min(max(uv[0], 0), W - 1), min(max(uv[1], 0), H - 1)))
    pts = sorted(set(pts))
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo = []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    up = []
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]

# ---------------------------------------------------------------- labelling
_DIRS = []
for _i in range(32):                                      # Fibonacci sphere directions
    _z = 1 - 2 * (_i + .5) / 32; _r = math.sqrt(1 - _z * _z); _a = _i * 2.399963
    _DIRS.append(Vector((_r * math.cos(_a), _r * math.sin(_a), _z)))

CATEGORY = {}      # object name -> reason category of a point it hides ("wall", "human", "other_horse"); crops.py registers its objects here
def blocker_category(obname, name):
    """Why a point is hidden when this object is in front of it: own_body (the target horse itself, hair and rug included), other_horse,
    human, wall (the stall: walls, bars, door, partitions, feeders, buckets, hay: anything else)."""
    c = CATEGORY.get(obname)
    if c: return c
    inf = INFO[name]
    if obname in inf["parts"] or obname in inf.get("hair_objs", ()): return "own_body"
    for other, oi in INFO.items():
        if other != name and (obname in oi["parts"] or obname in oi.get("hair_objs", ())): return "other_horse"
    return "human" if obname.startswith(("person", "crop_person")) else "wall"

def label_horse(sc, cam, name, K, mask=None, names=None, with_box=True):
    """mask: optional HxW array, 0 = painted over. Points in the painted area become v=1, the box uses only what stays visible.
    Visibility: the rigged horse uses its skin vertex groups (INFO[name]["groups"], spec section 3: v=2 if the camera sees at
    least MIN_GROUP_FRACTION of the group); the procedural horse has no such groups and finds the skin around a joint with rays."""
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    cp = cam.matrix_world.translation; parts = INFO[name]["parts"]; scale = INFO[name]["scale"]
    groups = INFO[name].get("groups"); frac = {}; frac_nohair = {}
    hair = {}                                               # hair of every horse as seen by the camera: pixel -> {strand: depth}
    for hi, inf in enumerate(INFO.values()):
        for q, sid in zip(inf.get("hair_dense", ()), inf.get("hair_ids", ())):
            uv = project(cam, q)
            if uv is None or not (0 <= uv[0] < W and 0 <= uv[1] < H): continue
            d_ = hair.setdefault((int(uv[0]), int(uv[1])), {}); key = (hi, int(sid)); dq = (Vector(q) - cp).length
            if dq < d_.get(key, 1e9): d_[key] = dq
    names_ = list(INFO)
    def hair_front(q, dist):
        """The strands (horse index, strand id) that pass in front of the point within its 3x3 pixel neighbourhood."""
        uv = project(cam, q)
        if uv is None: return set()
        x, y = int(uv[0]), int(uv[1]); front = set()
        for yy in (y - 1, y, y + 1):
            for xx in (x - 1, x, x + 1):
                for key, dq in hair.get((xx, yy), {}).items():
                    if dq < dist - HAIR_DEPTH: front.add(key)
        return front
    def behind_hair(q, dist):
        """True if at least HAIR_MIN_STRANDS different strands pass in front of the point within its 3x3 pixel neighbourhood."""
        return len(hair_front(q, dist)) >= HAIR_MIN_STRANDS
    def first_hit(p):
        d = Vector(p) - cp; dist = d.length
        ok, loc, _n, _i, ob, _m = sc.ray_cast(dg, cp, d.normalized(), distance=dist + 5)
        return ok, loc, ob, dist
    def in_mask(uv):
        return mask is None or mask[min(int(uv[1]), H - 1), min(int(uv[0]), W - 1)] > 0
    def skin_fraction(c, r):
        """Procedural horse: find the real skin around a joint (rays from outside towards its centre), then count how much of it the camera sees."""
        seen = tot = 0; c = Vector(c); reach = 2.5 * r + 0.05
        for d in _DIRS:
            ok, loc, nrm, _i, ob, _m = sc.ray_cast(dg, c + d * reach, -d, distance=reach)
            if not ok or ob.name not in parts or (loc - c).length > 2.2 * r + 0.02: continue   # not this joint's skin
            tot += 1; q = loc + d * 0.004
            ok2, loc2, ob2, dist = first_hit(q)
            if (not ok2) or (loc2 - cp).length >= dist - 0.008: seen += 1
        return seen / tot if tot else 0.0
    def group_fraction(pts, hair=True, tol=0.008, blk=None):
        """Share of sample points the camera sees: a sample counts if nothing is hit before it on the ray from the camera
        (tol: how much earlier a hit may be and still be the sample's own surface) and it is not behind mane or tail hair.
        blk (a dict): counts what hides the samples that are not seen, by category (blocker_category)."""
        pts = pts[:: max(1, len(pts) // 60)]; seen = 0
        for q in pts:
            ok, loc, _ob, dist = first_hit(q)
            if (not ok) or (loc - cp).length >= dist - tol:
                hf = hair_front(q, dist) if hair else ()
                if len(hf) >= HAIR_MIN_STRANDS:
                    if blk is not None:
                        c_ = "own_body" if names_[next(iter(hf))[0]] == name else "other_horse"; blk[c_] = blk.get(c_, 0) + 1
                else: seen += 1
            elif blk is not None:
                c_ = blocker_category(_ob.name, name); blk[c_] = blk.get(c_, 0) + 1
        return seen / len(pts) if len(pts) else 0.0
    kp = []; reasons = {}; true_xy = {}; bind = INFO[name].get("bind") or {}
    for n in (names or KPT):
        p = K[n]; uv = project(cam, p); true_xy[n] = uv; blk = {}; fb = "own_body"
        if uv is None or not (0 <= uv[0] < W and 0 <= uv[1] < H): kp.append((0.0, 0.0, 0)); reasons[n] = "out_of_frame"; continue
        if groups is not None:
            fr = surf_frame(name, n, p)
            if fr is not None:
                # surface point: is the point, or anything within PROBE_R above the skin at it, in the camera's view?
                # (a labeller's click has that tolerance; a point seen edge-on, on a contour, still counts as visible)
                probe = np.array([fr[0] + d * (PROBE_R * scale) for d in _DIRS if d.dot(fr[1]) >= 0.1])
                frac[n] = group_fraction(probe, hair=True, tol=0.002, blk=blk); v = 2 if frac[n] >= MIN_PROBE_FRACTION else 1
                if DEBUG_FRACTIONS: frac_nohair[n] = [round(group_fraction(groups[n], hair=True), 3), round(group_fraction(probe, hair=False, tol=0.002), 3)]
            else:
                # joint, ear tip, tail tip: share of the skin group around it that the camera sees
                jt = n in RIG_JOINTS or bind.get(n, {}).get("kind") in ("bone", "bonept", "skinmid")   # == n in RIG_JOINTS for the 22
                hr = not jt and n != "tail_tip"  # strands of hair do not hide a whole joint
                frac[n] = group_fraction(groups[n], hair=hr, blk=blk)
                v = 2 if frac[n] >= (MIN_JOINT_FRACTION if jt else MIN_GROUP_FRACTION) else 1
                if DEBUG_FRACTIONS: frac_nohair[n] = [frac[n], round(group_fraction(groups[n], hair=False), 3)]
        elif n in SURF_TOL:
            ok, loc, ob, dist = first_hit(p)
            if (not ok) or (loc - cp).length >= dist - 1e-4: v = 2
            elif ob.name in parts and (loc - Vector(p)).length <= SURF_TOL[n] * scale: v = 2
            else: v = 1; fb = blocker_category(ob.name, name)
        else:
            v = 2 if skin_fraction(p, JOINT_R[n] * scale) >= MIN_SKIN_FRACTION else 1
        if v == 2 and not in_mask(uv): v = 1
        # reason of v=1 (the order is the order of what the camera sees first: the painted area covers everything, then the nearest thing in the way)
        reasons[n] = None if v == 2 else "zone" if not in_mask(uv) else (max(blk, key=blk.get) if blk else fb)
        kp.append((uv[0], uv[1], v))
    if not with_box: return dict(box=None, kp=kp, frac=frac, frac_nohair=frac_nohair, reasons=reasons, true_xy=true_xy)
    xs = []; ys = []
    for part in parts:
        ev = bpy.data.objects[part].evaluated_get(dg); me = ev.to_mesh(); step = max(1, len(me.vertices) // 15000)
        for vi in range(0, len(me.vertices), step):
            p = ev.matrix_world @ me.vertices[vi].co; uv = project(cam, p)
            if uv is None or not (0 <= uv[0] < W and 0 <= uv[1] < H) or not in_mask(uv): continue
            ok, loc, ob, dist = first_hit(p)
            if ok and (loc - cp).length < dist - 0.03: continue           # hidden vertex
            xs.append(uv[0]); ys.append(uv[1])
        ev.to_mesh_clear()
    for p in INFO[name].get("hair_pts", ()):                               # mane and tail strands (not part of the mesh)
        uv = project(cam, p)
        if uv is None or not (0 <= uv[0] < W and 0 <= uv[1] < H) or not in_mask(uv): continue
        ok, loc, ob, dist = first_hit(p)
        if ok and (loc - cp).length < dist - 0.03: continue
        xs.append(uv[0]); ys.append(uv[1])
    if not xs: return None
    return dict(box=(min(xs), min(ys), max(xs), max(ys)), kp=kp, frac=frac, frac_nohair=frac_nohair, reasons=reasons, true_xy=true_xy)

def label_extra(sc, cam, name, mask=None):
    """Labels of the 15 S37 extra points (KPT_EXTRA) for the current pose, same projection and visibility rules as label_horse.
    Call right after label_horse on the same pose. Returns dict(kp, reasons, true_xy, frac) or None when extras are off."""
    Kx = INFO[name].get("K_extra")
    if not Kx: return None
    return label_horse(sc, cam, name, Kx, mask=mask, names=KPT_EXTRA, with_box=False)

def yolo_line(lab):
    x1, y1, x2, y2 = lab["box"]
    v = [0, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
    for x, y, vis in lab["kp"]: v += [x / W, y / H, vis]
    return " ".join(str(a) if isinstance(a, int) else f"{a:.6f}" for a in v)

def valid(lab):
    if lab is None: return False
    x1, y1, x2, y2 = lab["box"]
    return sum(1 for k in lab["kp"] if k[2] == 2) >= 3 and min(x2 - x1, y2 - y1) >= 24

def render(sc, path):
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)

def pixel_box(sc, name, path, mask=None, samples=64):
    """Reference box from pixels: render with every other object as a holdout and read the alpha channel.
    A pixel counts if the horse covers more than half of it; with more samples single flyaway hairs stop counting."""
    from PIL import Image
    parts = INFO[name]["parts"]
    old = (sc.render.film_transparent, sc.cycles.samples, sc.cycles.use_denoising, sc.render.image_settings.color_mode)
    sc.render.film_transparent = True; sc.cycles.samples = samples; sc.cycles.use_denoising = False; sc.render.image_settings.color_mode = 'RGBA'
    for o in sc.objects:
        if o.type in ('MESH', 'CURVES', 'CURVE') and o.name not in parts and o.name not in INFO[name].get("hair_objs", ()): o.is_holdout = True
    render(sc, path); a = np.asarray(Image.open(path).convert("RGBA"))[..., 3] > 127
    for o in sc.objects:
        if o.type in ('MESH', 'CURVES', 'CURVE'): o.is_holdout = False
    sc.render.film_transparent, sc.cycles.samples, sc.cycles.use_denoising, sc.render.image_settings.color_mode = old
    if mask is not None: a &= mask > 0
    ys, xs = np.nonzero(a)
    return None if len(xs) == 0 else (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))

# ---------------------------------------------------------------- independent visibility check (marker pass)
_LV = (0, 128, 255)
MARKER_RGB = sorted(((r, g, b) for r in _LV for g in _LV for b in _LV), key=lambda c: -sum(c))[:len(KPT)]   # 22 distinct colours

MARKER_SCALE = 4          # the marker pass is rendered at four times the frame size, so that small markers cover enough pixels

def surf_frame(name, k, P):
    """For a surface point of the rigged horse: (the point moved exactly onto the skin, outward unit normal), else None.
    The sign of the mesh normal cannot be trusted (some parts, the hooves, have it flipped): the centroid of the skin
    around the point lies inside the body and tells which way is out."""
    inf = INFO[name]
    if inf.get("model") != "rig": return None
    b = inf["bind"][k]
    if b["kind"] != "surf" or "_ear" in k: return None
    ev = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get()); M = ev.matrix_world
    ok, loc, nrm, _i = ev.closest_point_on_mesh(M.inverted() @ Vector(P))
    if not ok: return None
    Ps = M @ loc; n = (M.to_3x3() @ nrm).normalized()
    if n.dot(Vector(inf["inner_c"][k]) - Ps) > 0: n = -n
    return Ps, n

def marker_spec(name, k, P):
    """(centre, radius) of the marker sphere of one keypoint. A surface point gets a small sphere centred on the skin;
    a joint gets a sphere at the joint centre just large enough to break through the skin around it."""
    inf = INFO[name]
    if inf.get("model") != "rig": return P, (JOINT_R[k] * 1.25 if k in JOINT_R else PROBE_R) * inf["scale"]
    fr = surf_frame(name, k, P)
    return (fr[0] if fr else P), inf["bind"][k]["reach"] * bpy.data.objects[inf["rig"]].matrix_world.to_scale().x

def marker_pass(sc, name, K, path, mask=None):
    """Second render of the same frame: a small glowing sphere of its own colour at each of the 22 points, everything else black
    (and still in the way, hair included). Then a third render with the markers alone, as the unoccluded reference.
    Returns {keypoint: (pixels seen, pixels with nothing in the way)}; with a mask only pixels inside the stall zone count."""
    from PIL import Image
    lin = lambda c: tuple(((x / 255 + 0.055) / 1.055) ** 2.4 if x / 255 > 0.04045 else x / 255 / 12.92 for x in c)
    black = mat("mk_black", (0, 0, 0), 1.0); marks = []; saved_m = []; saved_h = []
    specs = {k: marker_spec(name, k, K[k]) for k in KPT}     # before the materials change (needs the evaluated mesh)
    for o in sc.objects:
        if o.type in ('MESH', 'CURVES', 'CURVE'):
            for sl in o.material_slots: saved_m.append((sl, sl.material)); sl.material = black
        elif o.type == 'LIGHT': saved_h.append((o, o.hide_render)); o.hide_render = True
    for k, col in zip(KPT, MARKER_RGB):
        c, r = specs[k]
        marks.append(sphere("mk_" + k, r, c, mat("mk_m_" + k, lin(col), 1.0, emit=1.0)))
    bg = sc.world.node_tree.nodes.get("Background"); old_bg = bg.inputs[1].default_value; bg.inputs[1].default_value = 0.0
    cy = sc.cycles; old = (cy.samples, cy.use_denoising, cy.filter_width, sc.render.dither_intensity, cy.use_adaptive_sampling)
    old_ev = sc.view_settings.exposure; sc.view_settings.exposure = 0.0     # the marker colours must come out exactly (auto exposure would saturate them)
    cy.samples = 2; cy.use_denoising = False; cy.filter_width = 0.01; sc.render.dither_intensity = 0.0; cy.use_adaptive_sampling = False
    old_pct = sc.render.resolution_percentage; sc.render.resolution_percentage = 100 * MARKER_SCALE
    big = None if mask is None else np.repeat(np.repeat(mask, MARKER_SCALE, axis=0), MARKER_SCALE, axis=1)
    def count():
        render(sc, path); a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
        q = (a + 64) // 128                                  # each channel -> 0, 1 or 2
        lit = a.max(axis=2) > 90
        if big is not None: lit &= big > 0
        code = q[..., 0] * 9 + q[..., 1] * 3 + q[..., 2]
        return [int((lit & (code == (c[0] // 127) * 9 + (c[1] // 127) * 3 + (c[2] // 127))).sum()) for c in MARKER_RGB]
    seen = count()
    if os.environ.get("NOCTA_KEEP_MARKERS") == "1": os.replace(path, path[:-4] + "_seen.png")   # keep the occluded pass too
    hidden = [(o, o.hide_render) for o in sc.objects if o.type in ('MESH', 'CURVES', 'CURVE') and o not in marks]
    for o, _h in hidden: o.hide_render = True
    alone = count()
    for o, h in hidden + saved_h: o.hide_render = h
    for sl, m in saved_m: sl.material = m
    for o in marks: me_ = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me_)
    bg.inputs[1].default_value = old_bg
    cy.samples, cy.use_denoising, cy.filter_width, sc.render.dither_intensity, cy.use_adaptive_sampling = old
    sc.render.resolution_percentage = old_pct; sc.view_settings.exposure = old_ev
    return {k: (seen[i], alone[i]) for i, k in enumerate(KPT)}
