"""Task 6: frames where only a part of the horse is visible. Used by gen.py with `--features all,stalls,crops [--crop-share 0.3]`.

Six kinds of cut (CROP_KINDS), assigned to the accepted frames in turn, so the share and the split between the kinds are exact:
  frame_edge   head, rump or legs are outside the frame (the camera is turned away from them)
  wall         a wall, door, partition or feeder stands between the camera and part of the horse
  human        a person stands in front of part of the horse
  other_horse  another horse stands in front of part of the horse
  close_camera the camera is close to the horse and the horse does not fit
  zone_edge    the painted (grey) area of the stall zone covers part of the horse
The setup functions only place things (camera, occluder, mask) by cheap geometry; the labels themselves are made by
nocta_synth.label_horse(), which also says why every point is hidden (reasons). gen.py checks afterwards that the intended cause
really hides at least one point (`achieved`)."""
import math, numpy as np, bpy
from mathutils import Vector, Matrix
from PIL import Image
import nocta_synth as ns

CROP_KINDS = ("frame_edge", "wall", "human", "other_horse", "close_camera", "zone_edge")
REASON_OF = dict(frame_edge="out_of_frame", close_camera="out_of_frame", wall="wall", human="human", other_horse="other_horse", zone_edge="zone")
REASONS = ("out_of_frame", "zone", "own_body", "wall", "human", "other_horse")
GROUPS = dict(head=("l_eye", "r_eye", "nose", "l_ear", "r_ear", "neck"),
              rump=("tail_base", "croup", "tail_tip", "l_stifle", "r_stifle", "l_hock", "r_hock"),
              legs=("l_front_hoof", "r_front_hoof", "l_hind_hoof", "r_hind_hoof", "l_carpus", "r_carpus"),
              body=("withers", "croup", "l_shoulder", "r_shoulder", "l_stifle", "r_stifle"))
IDX = {k: i for i, k in enumerate(ns.KPT)}
MIN_OUT, MAX_OUT = 3, 11            # points out of the frame (or hidden) of 22 that a cut should produce

def kind_of_frame(i, share):
    """Frame number i (counting accepted frames) -> crop kind or None. Exactly floor(n*share) crop frames among n, kinds in turn."""
    if int((i + 1) * share + 1e-9) > int(i * share + 1e-9): return CROP_KINDS[(int((i + 1) * share + 1e-9) - 1) % len(CROP_KINDS)]
    return None

def out_flags(cam, K):
    """For each of the 22 points: True if it is outside the frame (or cannot be imaged by the lens at all)."""
    r = []
    for n in ns.KPT:
        uv = ns.project(cam, K[n]); r.append(uv is None or not (0 <= uv[0] < ns.W and 0 <= uv[1] < ns.H))
    return r

# ------------------------------------------------------------------------------------------------ camera cuts
def setup_frame_edge(rng, cam, K):
    """Turn the camera about its own centre (pan and tilt) until a group of points leaves the frame."""
    base = cam.matrix_world.copy(); grp = rng.choice(("head", "rump", "legs")); names = GROUPS[grp]
    for _ in range(500):
        a = rng.uniform(0.12, 1.3); phi = rng.uniform(0, 2 * math.pi)
        cam.matrix_world = base @ Matrix.Rotation(a * math.sin(phi), 4, 'X') @ Matrix.Rotation(a * math.cos(phi), 4, 'Y')
        out = out_flags(cam, K); n_o = sum(out); g_o = sum(out[IDX[k]] for k in names)
        if MIN_OUT <= n_o <= MAX_OUT and g_o >= max(2, len(names) // 2) and (22 - n_o) >= 8:
            bpy.context.view_layer.update(); return dict(group=grp, n_out=n_o, turn_deg=round(math.degrees(a), 1))
    cam.matrix_world = base; bpy.context.view_layer.update(); return None

def setup_close(rng, cam, K):
    """Move the camera towards the horse along its line of sight (and aim at one part) until the horse does not fit in the frame."""
    pos0 = cam.matrix_world.translation.copy(); grp = rng.choice(tuple(GROUPS)); names = GROUPS[grp]
    tgt = sum((Vector(K[k]) for k in names), Vector()) / len(names); allp = [Vector(K[k]) for k in ns.KPT]
    base = cam.matrix_world.copy()
    for _ in range(300):
        aim = tgt + Vector((rng.uniform(-.35, .35), rng.uniform(-.35, .35), rng.uniform(-.25, .25))); d = rng.uniform(0.6, 1.7)
        if (pos0 - tgt).length <= d + 0.2: continue
        pos = tgt + (pos0 - tgt).normalized() * d
        if pos.z < 0.5 or min((pos - q).length for q in allp) < 0.45: continue
        q = (aim - pos).to_track_quat('-Z', 'Y'); cam.matrix_world = Matrix.Translation(pos) @ q.to_matrix().to_4x4()
        out = out_flags(cam, K); n_o = sum(out)
        if MIN_OUT <= n_o <= MAX_OUT and 22 - n_o >= 8:
            bpy.context.view_layer.update(); return dict(group=grp, n_out=n_o, cam_dist_m=round(d, 2))
    cam.matrix_world = base; bpy.context.view_layer.update(); return None

# ------------------------------------------------------------------------------------------------ zone cut
def cut_zone(rng, cam, K, mk):
    """The painted area of the zone takes one side of a line through the horse (a hand-drawn zone that is too tight there).
    Returns (mask image, mask array, info) or None. mk: the zone mask array (255 inside)."""
    uvs = {n: ns.project(cam, K[n]) for n in ns.KPT}
    ins = {n: uv for n, uv in uvs.items() if uv and 0 <= uv[0] < ns.W and 0 <= uv[1] < ns.H and mk[min(int(uv[1]), ns.H - 1), min(int(uv[0]), ns.W - 1)] > 0}
    if len(ins) < 10: return None
    names = list(ins); P = np.array([ins[n] for n in names]); yy, xx = np.mgrid[0:ns.H, 0:ns.W]
    for _ in range(200):
        ang = rng.uniform(0, 2 * math.pi); nv = np.array([math.cos(ang), math.sin(ang)]); s = P @ nv
        thr = float(np.quantile(s, rng.uniform(0.3, 0.75))); gone = int((s > thr).sum())
        if MIN_OUT <= gone <= MAX_OUT and len(names) - gone >= 6:
            m2 = np.array(mk); m2[(nv[0] * xx + nv[1] * yy) > thr] = 0
            return Image.fromarray(m2), m2, dict(n_painted=gone, angle_deg=round(math.degrees(ang), 1), painted_share=round(float((np.array(mk) > 0).sum() - (m2 > 0).sum()) / max(1, (np.array(mk) > 0).sum()), 3))
    return None

# ------------------------------------------------------------------------------------------------ occluders: cheap geometry for the search
_T = np.linspace(0.03, 0.97, 100)[:, None]
def hidden_by(c, P, inside):
    """Which points of P (m, 3) are hidden from the camera position c by a solid: inside(points) -> bool array. Samples the ray."""
    pts = c[None, None, :] + _T[None] * (P[:, None, :] - c[None, None, :]); m = P.shape[0]
    return inside(pts.reshape(-1, 3)).reshape(m, -1).any(axis=1)

def _local(pts, centre, yaw):
    d = pts - centre; ca, sa = math.cos(-yaw), math.sin(-yaw)
    return np.stack([ca * d[:, 0] - sa * d[:, 1], sa * d[:, 0] + ca * d[:, 1], d[:, 2]], axis=1)
def inside_box(centre, yaw, half): return lambda p: (np.abs(_local(p, np.asarray(centre), yaw)) <= np.asarray(half)).all(axis=1)
def inside_cyl(x, y, r, h): return lambda p: (np.hypot(p[:, 0] - x, p[:, 1] - y) <= r) & (p[:, 2] >= 0) & (p[:, 2] <= h)
def inside_ell(centre, yaw, semi): return lambda p: ((_local(p, np.asarray(centre), yaw) / np.asarray(semi)) ** 2).sum(axis=1) <= 1.0

def _setup(horse, K):
    c0 = None; P = np.array([[*K[n]] for n in ns.KPT]); xy = ns.INFO[horse].get("xy")
    xy = np.asarray(xy)[:: max(1, len(xy) // 1500)] if xy is not None else P[:, :2]
    return P, xy

def _search(rng, cam, horse, K, cand_fn, lo=3, hi=10, tries=500, keep=4):
    """cand_fn(rng, grp_centre_xy, grp) -> (candidate, inside function, footprint ok function) ... returns up to `keep` candidates that
    hide between lo and hi of the 22 points, at least one of them from the chosen group."""
    P, xy = _setup(horse, K); c = np.array(cam.matrix_world.translation); found = []
    grp = rng.choice(("head", "rump", "legs", "body")); gi = [IDX[k] for k in GROUPS[grp]]
    g_c = P[gi].mean(axis=0)
    for _ in range(tries):
        cand, inside, foot_ok = cand_fn(rng, g_c, c)
        if not foot_ok(xy): continue
        h = hidden_by(c, P, inside); n = int(h.sum())
        if lo <= n <= hi and h[gi].any() and 22 - n >= 8: found.append((cand, n, grp))
        if len(found) >= keep: break
    return found

_WOOD = [(0.42, 0.28, 0.16), (0.55, 0.40, 0.25), (0.30, 0.20, 0.12), (0.62, 0.58, 0.5)]
_PAINT = [(0.12, 0.25, 0.14), (0.15, 0.2, 0.35), (0.45, 0.12, 0.1), (0.6, 0.6, 0.58), (0.3, 0.3, 0.32)]

def setup_wall(rng, sc, cam, horse, K):
    """Wall, door, partition or feeder (equally often) between the camera and part of the horse. Returns info or None."""
    sub = rng.choice(("wall", "door", "partition", "feeder"))
    def cand_fn(rng, g_c, c):
        va = math.atan2(g_c[1] - c[1], g_c[0] - c[0]); r = rng.uniform(0.0, 1.7); a = rng.uniform(0, 2 * math.pi)
        x, y = g_c[0] + r * math.cos(a), g_c[1] + r * math.sin(a); yaw = va + math.pi / 2 + rng.uniform(-0.6, 0.6)
        if sub == "wall": w, t, h = rng.uniform(1.2, 2.6), 0.12, rng.uniform(2.2, 2.7)
        elif sub == "door": w, t, h = rng.uniform(0.8, 1.15), 0.05, rng.uniform(1.9, 2.1)
        elif sub == "partition": w, t, h = rng.uniform(1.0, 2.2), 0.05, rng.uniform(0.9, 1.4)
        else: w, t, h = rng.uniform(0.5, 0.9), rng.uniform(0.3, 0.4), rng.uniform(0.25, 0.4)
        zc = h / 2 if sub != "feeder" else rng.uniform(0.7, 1.25)
        cand = dict(sub=sub, c=(x, y, zc), yaw=yaw, size=(w, t, h))
        def foot_ok(xy):
            l = _local(np.column_stack([xy, np.zeros(len(xy))]), np.array([x, y, 0.0]), yaw)
            return not ((np.abs(l[:, 0]) < w / 2 + 0.1) & (np.abs(l[:, 1]) < t / 2 + 0.1)).any()
        return cand, inside_box(cand["c"], yaw, (w / 2, t / 2, h / 2)), foot_ok
    found = _search(rng, cam, horse, K, cand_fn)
    if not found: return None
    cand, n, grp = rng.choice(found); x, y, zc = cand["c"]; w, t, h = cand["size"]
    col = rng.choice(_WOOD if sub in ("wall", "partition") else _PAINT)
    o = ns.box(f"occ_{sub}", (w, t, h), (x, y, zc), ns.mat(f"occ_{sub}_m", col, rng.uniform(0.5, 0.9), mottle=rng.uniform(8, 30) if sub != "feeder" else 0.0))
    o.rotation_euler = (0, 0, cand["yaw"]); ns.CATEGORY[o.name] = "wall"
    if sub == "feeder":                                          # a feeder on a stand
        p = ns.box("occ_feeder_post", (0.08, 0.08, zc - h / 2), (x, y, (zc - h / 2) / 2), ns.mat("occ_post_m", (0.3, 0.3, 0.3), 0.5)); ns.CATEGORY[p.name] = "wall"
    bpy.context.view_layer.update()
    return dict(sub=sub, group=grp, n_hidden_est=n, size_m=[round(v, 2) for v in cand["size"]])

def setup_human(rng, sc, cam, horse, K, inside_stall):
    """A person standing between the camera and part of the horse (inside the stall, not in the horse)."""
    def cand_fn(rng, g_c, c):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(0.0, 1.6); x, y = g_c[0] + r * math.cos(a), g_c[1] + r * math.sin(a)
        hh = rng.uniform(0.92, 1.08) * 1.75
        def foot_ok(xy): return inside_stall(x, y) and np.hypot(xy[:, 0] - x, xy[:, 1] - y).min() >= 0.32
        return dict(x=x, y=y, h=hh), inside_cyl(x, y, 0.26, hh), foot_ok
    found = _search(rng, cam, horse, K, cand_fn)
    if not found: return None
    cand, n, grp = rng.choice(found)
    ns.make_person("crop_person", (cand["x"], cand["y"]), rng.uniform(0, 2 * math.pi), rng=rng)
    for o in bpy.data.objects:
        if o.name.startswith("crop_person"): ns.CATEGORY[o.name] = "human"
    bpy.context.view_layer.update(); return dict(group=grp, n_hidden_est=n)

def real_blockers(sc, cam, K, horse):
    """Ray from the camera to each of the 22 points: category of what is hit first if it is in front of the point (else absent)."""
    dg = bpy.context.evaluated_depsgraph_get(); dg.update(); cp = cam.matrix_world.translation; res = {}
    for n in ns.KPT:
        p = Vector(K[n]); d = p - cp; dist = d.length
        ok, loc, _nrm, _i, ob, _m = sc.ray_cast(dg, cp, d.normalized(), distance=dist)
        if ok and (loc - cp).length < dist - 0.02: res[n] = ns.blocker_category(ob.name, horse)
    return res

def setup_other_horse(rng, sc, cam, horse, K, build, kind_pose="standing"):
    """Another horse standing in front of part of the horse. build(): builds the (not yet posed) neighbour and returns its name.
    The neighbour is placed by the cheap search, then moved until a real ray test says that it hides a point (at most 4 places)."""
    def cand_fn(rng, g_c, c):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(0.3, 2.0); x, y = g_c[0] + r * math.cos(a), g_c[1] + r * math.sin(a); yaw = rng.uniform(0, 2 * math.pi)
        def foot_ok(xy):                                          # the body (and head, neck) of the other horse must not be in the target horse
            l = _local(np.column_stack([xy, np.zeros(len(xy))]), np.array([x, y, 0.0]), yaw)
            return not (((l[:, 0] / 1.25) ** 2 + (l[:, 1] / 0.5) ** 2) < 1.0).any()
        return dict(x=x, y=y, yaw=yaw), inside_ell((x, y, 1.0), yaw, (0.7, 0.3, 0.55)), foot_ok
    found = _search(rng, cam, horse, K, cand_fn, lo=3, hi=10, keep=4)
    if not found: return None
    name = build()
    for cand, n, grp in found:
        ns.pose_horse_rig(name, ns.pose_dict(kind_pose, rng), (cand["x"], cand["y"]), cand["yaw"]); bpy.context.view_layer.update()
        rb = real_blockers(sc, cam, K, horse)
        if sum(1 for v in rb.values() if v == "other_horse") >= 2: return dict(group=grp, n_hidden_est=n, n_hidden_ray=sum(1 for v in rb.values() if v == "other_horse"))
    return None
