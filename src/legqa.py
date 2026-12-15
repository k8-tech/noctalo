"""v0.11m2: hard leg QA for posed rig horses (bone lengths, joint angles, leg interpenetration).

Why: in v0.11m the IK legs stretched like plasticine during motion (cannon / forearm / gaskin long and thin, a hind leg much longer than
the others). Real leg bones never change length. The old QA (sole z, slip, posecheck head/neck) never measured bone length.

measure(name) -> dict with
  ratio      deform bone -> pose length / rest length (armature space, so the rig's world scale and build anisotropy do not count)
  seg        anatomical segment -> ratio (two DEF halves joined: head of the first to tail of the second)
  ang        joint -> signed flexion angle relative to rest, degrees, sign as nocta_synth._rot rx: + = the distal segment swings back
  hoof_gap   minimum 3D distance between hoof centres of different legs (m, world)
  cannon_gap minimum distance between the lower leg (cannon + pastern) segments of the left and right leg of the same pair (m, world)
check(m, scale) -> list of broken rules (empty = ok). Limits are in LIMITS below; distances scale with the horse (s0 / 0.8626).
"""
import math
import numpy as np

STRETCH_TOL = 0.01                      # |pose length / rest length - 1| <= 1 %
# anatomical segment -> DEF bones (halves are B-bone splits of one Rigify bone)
SEGMENTS = {}
for s in "LR":
    SEGMENTS.update({
        f"scapula.{s}": [f"DEF-shoulder.{s}"], f"humerus.{s}": [f"DEF-upper_arm.{s}", f"DEF-upper_arm.{s}.001"],
        f"forearm.{s}": [f"DEF-forearm.{s}", f"DEF-forearm.{s}.001"], f"f_cannon.{s}": [f"DEF-forefoot.{s}", f"DEF-forefoot.{s}.001"],
        f"f_pastern.{s}": [f"DEF-f_toe.{s}"], f"f_hoof.{s}": [f"DEF-f_hoof.{s}"],
        f"femur.{s}": [f"DEF-thigh.{s}", f"DEF-thigh.{s}.001"], f"tibia.{s}": [f"DEF-lower_leg.{s}", f"DEF-lower_leg.{s}.001"],
        f"h_cannon.{s}": [f"DEF-hind_foot.{s}", f"DEF-hind_foot.{s}.001"], f"h_pastern.{s}": [f"DEF-r_toe.{s}"], f"h_hoof.{s}": [f"DEF-r_hoof.{s}"]})
LEG_BONES = sorted({b for v in SEGMENTS.values() for b in v})
# joints: (proximal segment, distal segment)
JOINTS = {}
for s in "LR":
    JOINTS.update({f"elbow.{s}": (f"humerus.{s}", f"forearm.{s}"), f"carpus.{s}": (f"forearm.{s}", f"f_cannon.{s}"),
                   f"f_fetlock.{s}": (f"f_cannon.{s}", f"f_pastern.{s}"), f"stifle.{s}": (f"femur.{s}", f"tibia.{s}"),
                   f"hock.{s}": (f"tibia.{s}", f"h_cannon.{s}"), f"h_fetlock.{s}": (f"h_cannon.{s}", f"h_pastern.{s}")})
# Flexion relative to the rest pose (degrees, + = distal segment swings back). Walk ranges from equine gait kinematics
# (carpus flexes up to ~70-80 deg in swing and does not hyper-extend; the hock never opens past ~10-15 deg over the standing angle;
# the fetlock extends (sinks) under load ~15-25 deg and flexes in swing). Generous for the extremes of pawing / pointing, tight on
# the impossible direction (hyper-extension), which is what a stretched / snapped IK leg produces.
LIMITS = {"elbow": (-95.0, 12.0), "carpus": (-5.0, 110.0), "f_fetlock": (-35.0, 110.0),
          "stifle": (-15.0, 80.0), "hock": (-85.0, 15.0), "h_fetlock": (-35.0, 110.0)}
MIN_HOOF_GAP = 0.09                     # m at s0 = 0.8626: two hoof centres closer than this = hooves inside each other
MIN_CANNON_GAP = 0.055                  # m: left / right cannon + pastern axes closer than this = legs pass through each other
_REST = {}


def _seg_dirs(rig, pbs, use_rest=False):
    out = {}
    for k, bones in SEGMENTS.items():
        if use_rest: h, t = rig.data.bones[bones[0]].head_local, rig.data.bones[bones[-1]].tail_local
        else: h, t = pbs[bones[0]].head, pbs[bones[-1]].tail
        out[k] = (np.array(h), np.array(t))
    return out


def _signed(a, b, lat):
    """Signed angle (deg) from direction a to direction b about the axis lat (both projected on the plane normal to lat)."""
    a = a - lat * a.dot(lat); b = b - lat * b.dot(lat)
    return math.degrees(math.atan2(np.cross(a, b).dot(lat), a.dot(b)))


def _seg_dist(p1, q1, p2, q2):
    """Minimum distance between segments p1-q1 and p2-q2 (sampled, exact enough for 1 mm)."""
    t = np.linspace(0, 1, 21)[:, None]; A = p1 + (q1 - p1) * t; B = p2 + (q2 - p2) * t
    return float(np.min(np.linalg.norm(A[:, None] - B[None], axis=2)))


def measure(name):
    import bpy, nocta_synth as ns
    inf = ns.INFO[name]; rig = bpy.data.objects[inf["rig"]]
    re = rig.evaluated_get(bpy.context.evaluated_depsgraph_get()); pbs = re.pose.bones
    ratio = {b: round(float((pbs[b].tail - pbs[b].head).length / rig.data.bones[b].length), 4) for b in LEG_BONES}
    S = _seg_dirs(rig, pbs); key = rig.name
    if key not in _REST: _REST[key] = _seg_dirs(rig, None, True)
    R = _REST[key]
    seg = {k: round(float(np.linalg.norm(S[k][1] - S[k][0]) / np.linalg.norm(R[k][1] - R[k][0])), 4) for k in SEGMENTS}
    lat = np.array((1.0, 0.0, 0.0))                       # armature X = the horse's left (rest pose faces -Y)
    ang = {}
    for j, (p, d) in JOINTS.items():
        a = _signed(S[p][1] - S[p][0], S[d][1] - S[d][0], lat); a0 = _signed(R[p][1] - R[p][0], R[d][1] - R[d][0], lat)
        # sign: + = distal segment swings back (towards +Y in armature space, the horse faces -Y): rotation about +X from -Z towards +Y is +
        ang[j] = round((a - a0 + 180) % 360 - 180, 2)
    M = np.array(rig.matrix_world)
    W = lambda v: (M @ np.append(v, 1.0))[:3]
    hoof = {s: W(S[s][1]) for s in ("f_hoof.L", "f_hoof.R", "h_hoof.L", "h_hoof.R")}
    names = list(hoof); hoof_gap = min(float(np.linalg.norm(hoof[a] - hoof[b])) for i, a in enumerate(names) for b in names[i + 1:])
    cannon_gap = min(_seg_dist(W(S[f"{c}_cannon.L"][0]), W(S[f"{c}_pastern.L"][1]), W(S[f"{c}_cannon.R"][0]), W(S[f"{c}_pastern.R"][1])) for c in ("f", "h"))
    return dict(ratio=ratio, seg=seg, ang=ang, hoof_gap=round(hoof_gap, 4), cannon_gap=round(cannon_gap, 4))


def max_stretch(m):
    """Largest |ratio - 1| over all leg deform bones, and the bone."""
    b = max(m["ratio"], key=lambda k: abs(m["ratio"][k] - 1)); return abs(m["ratio"][b] - 1), b


def check(m, s0=0.8626):
    bad = []
    st, b = max_stretch(m)
    if st > STRETCH_TOL: bad.append(f"stretch:{b}:{m['ratio'][b]:.3f}")
    for j, a in m["ang"].items():
        lo, hi = LIMITS[j.split(".")[0]]
        if not lo <= a <= hi: bad.append(f"angle:{j}:{a:.1f}")
    k = s0 / 0.8626
    if m["hoof_gap"] < MIN_HOOF_GAP * k: bad.append(f"hoof_gap:{m['hoof_gap']:.3f}")
    if m["cannon_gap"] < MIN_CANNON_GAP * k: bad.append(f"cannon_gap:{m['cannon_gap']:.3f}")
    return bad
