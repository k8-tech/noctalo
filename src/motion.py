"""v0.11m: continuous, physically plausible motion of a horse in a box (series datasets).

Why: in v0.10s many frames of a series were near-identical standing frames, and pose_v10s learned to keep the legs still (a mean standing
leg pose). Here the horse never stands frozen: it walks, turns, backs, steps on the spot, shifts its weight, paws, points a front leg, sniffs
the floor while walking, and its head, ears and tail move all the time.

Two parts:
1. plan() - pure Python (no bpy). A body path (x, y, heading) in the stall at 30 Hz with smooth starts / stops, and a foot-placement engine:
   every hoof is either PLANTED (fixed world position on the floor, so it cannot slide, sink or float) or in SWING (lift-off -> arc -> landing at
   a target chosen from where the body will be). Gaits:
     walk   4-beat lateral sequence LH, LF, RH, RF (phase offsets 0, .27, .5, .77), duty factor 0.60-0.65 -> 2 or 3 hooves on the ground,
            stride length scaled to the box (22-32 % of its short side, 0.9-1.45 m), head nods twice per stride, croup rises / falls and rolls;
     turn   turn on the forehand (pivot between the front hooves) or on the haunches (pivot between the hind hooves), walk footfall, slower;
     back   rein-back: diagonal pairs (LH+RF, RH+LF), short steps;
     onspot small repeated steps on the spot (walk footfall, landing near the hoof's home +- 4 cm, heading drifts a few degrees);
     paw    one front leg reaches forward, scrapes back along the floor, lifts, repeats; the other three planted;
     shift  weight shifting between the hind legs: one hind hoof rests on the toe a little forward, the hip drops on that side, then the
            legs swap; the resting hoof rocks on the toe;
     point  one front hoof placed 20-30 cm forward and kept there, with weight shifting behind.
   The head layer (neck pitch / yaw, head pitch / yaw, ears, jaw) is smooth noise (2-3 sines with random phase per series) on top of a
   per-activity base (walk: head bob in sync with the stride; sniff: muzzle at the floor; looks to the side, at the camera, to the flank).
   Tail: continuous gentle swish plus occasional bigger swishes. The plan is rejected when the body would leave the stall.
2. setup() / pose_frame() - put a planned frame on the rig: IK legs whose controls are set to the planned world hoof positions, torso
   rise / fall, hip roll / pitch, FK neck / head / ears / tail; hair follows (lagged pose of 0.1 s earlier). Returns the 22 key points and
   the measured sole height / position of every hoof (for the contact and slip checks in gen.py).
"""
import math, random, os
import numpy as np

HOOVES = ("LF", "RF", "LH", "RH")
PAIR = dict(LF="RF", RF="LF", LH="RH", RH="LH")
TRACE = __import__("os").environ.get("NOCTA_MTRACE") == "1"
DIAG = {}                                                   # planner diagnostics of the last plan() call (brake steps per hoof)
IK = dict(LF="forefoot_ik.L", RF="forefoot_ik.R", LH="hind_foot_ik.L", RH="hind_foot_ik.R")
TOE = dict(LF="f_toe_ik.L", RF="f_toe_ik.R", LH="r_toe_ik.L", RH="r_toe_ik.R")
KP = dict(LF="l_front_hoof", RF="r_front_hoof", LH="l_hind_hoof", RH="r_hind_hoof")
WALK_PH = dict(LH=0.0, LF=0.27, RH=0.5, RF=0.77)          # lateral-sequence walk: LH, LF, RH, RF
DIAG_PH = dict(LH=0.0, RF=0.03, RH=0.5, LF=0.53)          # rein-back: diagonal pairs
SIM_HZ = 30
HEAD_TAU = float(os.environ.get("NOCTA_HEAD_TAU", "0.6"))     # s: how fast the head base follows a new activity (v0.12 short clips: 0.3)
import os
LEGFIX = os.environ.get("NOCTA_LEGFIX", "1") == "1"       # v0.11m2: reach-limited feet + rigid-bone legs (0 = v0.11m behaviour)
# v0.11m2 reach envelope of a planted hoof around its home, body frame, metres for the reference horse (s0 = 0.8626; scaled by K_SCALE):
# forward / back / lateral in (under the body) / lateral out. Inside it the leg reaches the hoof with no bone stretch: the fore limb as a
# straight column with at most ~4.5 cm of withers drop, the hind limb without opening the hock / stifle past their limits (legqa.LIMITS).
ENV = {"F": dict(fwd=0.20, back=0.30, lat_in=0.08, lat_out=0.14), "H": dict(fwd=0.38, back=0.10, lat_in=0.08, lat_out=0.14)}
WALKLAP = os.environ.get("NOCTA_WALKLAP", "1") == "1"     # v0.11m3: walk follows a lap track around the box (0 = v0.11m2 free steering)
LAP_W_MAX = 0.45                                            # rad/s: fastest walking turn the lateral reach of the legs allows (body slows on tighter arcs)
LIFT_R, BRAKE_R, LAND_R = 0.72, 0.96, 0.80
STEP_FWD = 0.78                                             # v0.11m3: walk landings at most this far towards the front edge (< LAND_R)                  # step when a planted hoof passes LIFT_R of its envelope; the body never moves a
K_SCALE = [1.0]                                             # planted hoof past BRAKE_R; landing targets are pulled inside LAND_R
# activity -> behaviour class (behaviour.py classes) and whether the horse is "moving" (Martin-Cirera's moving / non-moving output)
ACT = {"walk": ("moving", True), "sniff_walk": ("feeding", True), "turn_fore": ("moving", True), "turn_haunch": ("moving", True),
       "back": ("moving", True), "onspot": ("unstable", False), "paw": ("unstable", False), "shift": ("unstable", False), "point": ("unstable", False)}
GAIT = {"walk": "walk", "sniff_walk": "walk", "turn_fore": "walk", "turn_haunch": "walk", "back": "diag", "onspot": "walk",
        "paw": "paw", "shift": "shift", "point": "point"}


def _smooth_noise(rng, n_sines=3, fmin=0.08, fmax=0.6):
    """Sum of sines with random frequency / phase / weight, unit peak; f(t) in about [-1, 1]."""
    c = [(rng.uniform(fmin, fmax), rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.0)) for _ in range(n_sines)]
    s = sum(w for _f, _p, w in c)
    return lambda t: sum(w * math.sin(2 * math.pi * f * t + p) for f, p, w in c) / s


def _rot2(x, y, a): c, s = math.cos(a), math.sin(a); return x * c - y * s, x * s + y * c


def _ss(u): u = min(max(u, 0.0), 1.0); return u * u * (3 - 2 * u)


class _Body:
    def __init__(self, x, y, h): self.x, self.y, self.h = x, y, h; self.vx = self.vy = self.w = 0.0
    def to_world(self, bx, by, X=None, Y=None, H=None):
        X = self.x if X is None else X; Y = self.y if Y is None else Y; H = self.h if H is None else H
        dx, dy = _rot2(bx, by, H); return X + dx, Y + dy
    def predict(self, dt):
        """Body pose after dt with the current body-frame velocities (exact arc)."""
        x, y, h = self.x, self.y, self.h; n = max(1, int(dt * SIM_HZ))
        for _ in range(n):
            dx, dy = _rot2(self.vx, self.vy, h); x += dx * dt / n; y += dy * dt / n; h += self.w * dt / n
        return x, y, h


def make_script(rng, dur, kinds=None):
    """Random activity script of total length dur (s): list of [kind, seconds]. Every script mixes locomotion with at least one
    in-place activity; nothing is a frozen stand."""
    if kinds: return [[k, float(d)] for k, d in kinds]
    pools = [["walk", "shift", "turn_haunch", "walk"], ["onspot", "sniff_walk", "paw", "walk"], ["walk", "turn_fore", "back", "point"],
             ["shift", "walk", "turn_haunch", "onspot"], ["sniff_walk", "turn_fore", "walk", "shift"], ["walk", "back", "paw", "turn_haunch"],
             ["point", "walk", "onspot", "walk"], ["turn_haunch", "walk", "sniff_walk", "shift"]]
    seq = list(rng.choice(pools))
    if rng.random() < 0.5: seq = seq[1:] + seq[:1]
    w = {"walk": 1.6, "sniff_walk": 1.6, "turn_fore": 1.3, "turn_haunch": 1.3, "back": 1.0, "onspot": 1.3, "paw": 1.2, "shift": 1.6, "point": 1.6}
    raw = [w[k] * rng.uniform(0.7, 1.3) for k in seq]; s = sum(raw)
    return [[k, dur * r / s] for k, r in zip(seq, raw)]


def plan(rng, nframes, fps, homes, foot2d, fits, box, cam_xy=None, script=None, start=None, margin=0.24):
    """Plan one series. homes: hoof -> (x, y, z) in the body frame (x forward, y left, metres); foot2d: Nx2 body-frame points of the horse
    (rest pose, incl. hair) for the wall test; fits(xy_world Nx2, margin) -> bool; box = (cx, cy, sx, sy) of the stall; cam_xy = camera
    position (looks at the camera). Returns dict(frames=[...], prev=[...], script, params) or None (the body would leave the stall)."""
    cx, cy, sx, sy = box; dt = 1.0 / SIM_HZ; dur = nframes / fps
    script = make_script(rng, dur + 0.6, script)
    # ---- per-series parameters
    L = min(max(rng.uniform(0.22, 0.32) * min(sx, sy), 0.9), 1.45); Tw = rng.uniform(1.15, 1.45); v_walk = L / Tw
    duty = rng.uniform(0.60, 0.65); lift_f, lift_h = rng.uniform(0.07, 0.11), rng.uniform(0.05, 0.08)
    flex_f, flex_h = rng.uniform(22, 32), rng.uniform(28, 38); toe_f, toe_h = rng.uniform(-45, -30), rng.uniform(-20, -12)
    if LEGFIX:                                             # v0.11m2: stance sweep (stride x duty) must fit in the shortest envelope
        if WALKLAP:                                        # v0.11m3: the stance sweep must fit the USED part of the envelope (landing at
            Tw = rng.uniform(1.0, 1.25)                    # STEP_FWD of the front edge, lift by LIFT_R of the back edge), cadence of a real walk
            L = min(L, 0.92 * K_SCALE[0] * min(STEP_FWD * E["fwd"] + LIFT_R * E["back"] for E in ENV.values()) / duty)
        else: L = min(L, 0.9 * K_SCALE[0] * min(E["fwd"] + E["back"] for E in ENV.values()) / duty)
        v_walk = L / Tw
    P = dict(stride_m=round(L, 3), walk_T=round(Tw, 3), v_walk=round(v_walk, 3), duty=round(duty, 3), lift_front=round(lift_f, 3), lift_hind=round(lift_h, 3))
    fp_all = np.asarray(foot2d, float); fp_body = fp_all[:300] if WALKLAP else fp_all     # setup(): the first 300 points = rest pose
    def fits_at(x, y, h, m=margin, fp=None):
        fp = fp_all if fp is None else fp
        c, s = math.cos(h), math.sin(h); xy = np.stack([x + fp[:, 0] * c - fp[:, 1] * s, y + fp[:, 0] * s + fp[:, 1] * c], 1); return fits(xy, m)
    # ---- v0.11m3 lap track: a rounded rectangle (superellipse, n = 3) around the box centre, the largest one on which the horse (rest
    # footprint, heading along the track) keeps the wall margin everywhere; the walk follows it (pure pursuit), CW or CCW.
    xm = (homes["LF"][0] + homes["RF"][0] + homes["LH"][0] + homes["RH"][0]) / 4       # walking turns pivot about the middle of the hooves
    track = None
    if WALKLAP:
        u_ = np.linspace(0, 2 * np.pi, 360, endpoint=False); ex = 1.0 / 3.0
        for D in np.arange(0.7, 1.8, 0.05):
            a_, b_ = sx / 2 - D, sy / 2 - D
            if min(a_, b_) < 0.25: break
            tx = cx + a_ * np.sign(np.cos(u_)) * np.abs(np.cos(u_)) ** ex; ty = cy + b_ * np.sign(np.sin(u_)) * np.abs(np.sin(u_)) ** ex
            th = np.arctan2(np.gradient(ty), np.gradient(tx))                             # tangent heading (counter-clockwise)
            if all(fits_at(tx[i], ty[i], th[i], margin, fp_body) and fits_at(tx[i], ty[i], th[i] + math.pi, margin, fp_body) for i in range(0, 360, 6)):
                seg = np.hypot(np.diff(tx, append=tx[:1]), np.diff(ty, append=ty[:1]))
                track = dict(x=tx, y=ty, s=np.concatenate([[0.0], np.cumsum(seg)[:-1]]), L=float(seg.sum()), D=round(float(D), 2)); break
    lap_dir = [0.0]
    U_X = K_SCALE[0] * min(STEP_FWD * E["fwd"] + LIFT_R * E["back"] for E in ENV.values())          # used fore-aft / lateral reach
    U_Y = K_SCALE[0] * min(STEP_FWD * E["lat_out"] + LIFT_R * E["lat_in"] for E in ENV.values())
    LEVER = max(abs(homes[f][0] - xm) for f in HOOVES)                                                  # hoof distance from the turn pivot
    def lap_kappa(B_, look):
        """Pure pursuit on the track: curvature that steers the body towards the track point `look` metres ahead (in lap_dir)."""
        i = int(np.argmin(np.hypot(track["x"] - B_.x, track["y"] - B_.y)))
        if lap_dir[0] == 0.0:                                 # direction of travel: the one closer to the current heading
            j = (i + 1) % 360; tang = math.atan2(track["y"][j] - track["y"][i], track["x"][j] - track["x"][i])
            lap_dir[0] = 1.0 if math.cos(tang - B_.h) >= 0 else -1.0
        st = (track["s"][i] + lap_dir[0] * look) % track["L"]; k = int(np.searchsorted(track["s"], st)) % 360
        dx, dy = _rot2(track["x"][k] - B_.x, track["y"][k] - B_.y, -B_.h); Ld = max(math.hypot(dx, dy), 0.3)
        return 2.0 * dy / (Ld * Ld)
    # ---- start: a random place and heading that fits (with room to move)
    for _ in range(200):
        if start: x0, y0, h0 = start
        else: x0, y0, h0 = cx + rng.uniform(-0.3, 0.3) * sx, cy + rng.uniform(-0.3, 0.3) * sy, rng.uniform(0, 2 * math.pi)
        if fits_at(x0, y0, h0, margin + 0.05): break
        start = None
    else: return None
    B = _Body(x0, y0, h0)
    feet = {}
    for f in HOOVES:
        wx, wy = B.to_world(homes[f][0], homes[f][1]); feet[f] = dict(st="stance", pos=[wx, wy, homes[f][2]], yaw=B.h, toe_rest=0.0)
    # ---- head / tail noise
    nz = {k: _smooth_noise(rng) for k in ("np", "ny", "hp", "hy", "el", "er", "tl", "tz", "ty")}
    ear_fast = {k: _smooth_noise(rng, 2, 0.4, 1.2) for k in ("el", "er")}
    head_events = []                                   # (t0, t1, kind, value)
    t_ = rng.uniform(0.5, 2.0)
    while t_ < dur:
        kind = rng.choice(["look_side", "look_cam", "lower", "look_side", "look_cam"]); d = rng.uniform(1.0, 2.2)
        head_events.append((t_, t_ + d, kind, rng.choice([-1, 1]) * rng.uniform(22, 40))); t_ += d + rng.uniform(1.0, 3.0)
    swishes = []; t_ = rng.uniform(0.3, 2.5)
    while t_ < dur:
        d = rng.uniform(0.6, 1.1); swishes.append((t_, t_ + d, rng.choice([-1, 1]) * rng.uniform(4.0, 6.5))); t_ += d + rng.uniform(1.2, 3.5)
    # ---- state
    ovr_until = -9.0; ovr_stuck = -9.0; phi = rng.random(); T = Tw; seg_i = -1; seg_t0 = 0.0; kappa = 0.0; kappa_pref = 0.0; turn_dir = 1.0
    paw_foot = rng.choice(["LF", "RF"]); point_foot = rng.choice(["LF", "RF"]); rest_hind = rng.choice(["LH", "RH"]); next_swap = 0.0
    head_base = dict(np=12.0, sp=0.0, hp=8.0); hips_ry = 0.0; hips_rx = 0.0; dz = 0.0
    frames, prevs = [], []
    t_samples = [f / fps for f in range(nframes)]; lag = 0.1
    want = sorted([(ts, "f", i) for i, ts in enumerate(t_samples)] + [(ts - lag, "p", i) for i, ts in enumerate(t_samples)])
    t = -1.0; wi = 0                                      # 1 s of warm-up so the gait is already running at frame 0
    n_steps = int((dur + 1.0) / dt) + 2
    script_t = np.cumsum([0.0] + [d for _k, d in script])
    def seg_at(tt):
        j = int(np.searchsorted(script_t, max(tt, 0.0), side="right") - 1); return min(max(j, 0), len(script) - 1)
    def lift(f, t_now, T_now, target, dur_sw, height, toe_rest=0.0, flexmul=1.0, kind="swing", yaw=None):
        ft = feet[f]; front = f[1] == "F"
        ft.update(st=kind, p0=list(ft["pos"]), p1=[target[0], target[1], homes[f][2]], t0=t_now, t1=t_now + dur_sw, h=height,
                  flex=(flex_f if front else flex_h) * flexmul, toe=(toe_f if front else toe_h), yaw0=ft["yaw"], yaw1=yaw if yaw is not None else ft["yaw"],
                  rest1=toe_rest)
    def n_planted(): return sum(1 for g in HOOVES if feet[g]["st"] == "stance")
    def env_r(f, pos, X, Y, H):
        """v0.11m2: where a hoof at world pos sits in its reach envelope for the body at (X, Y, H): 0 = home, 1 = edge."""
        hx, hy = home_world(f, X, Y, H); ox, oy = _rot2(pos[0] - hx, pos[1] - hy, -H); E = ENV[f[1]]; k = K_SCALE[0]
        out_ = (oy > 0) == (f[0] == "L")
        return math.hypot(ox / (k * (E["fwd"] if ox > 0 else E["back"])), oy / (k * (E["lat_out"] if out_ else E["lat_in"])))
    def clamp_target(f, tgt, X, Y, H, rmax=LAND_R):
        """v0.11m2: pull a landing target towards the home at (X, Y, H) until it is inside rmax of the envelope."""
        r = env_r(f, tgt, X, Y, H)
        if r <= rmax: return tgt
        hx, hy = home_world(f, X, Y, H); w = rmax / r; return (hx + (tgt[0] - hx) * w, hy + (tgt[1] - hy) * w)
    def walk_target(f, sw, vxt, vyt, wt):
        """v0.11m3 walk landing: the hoof's home at mid-stance of the COMMANDED (not braked) body motion, shifted so that the stance sweep
        is centred on the used part of the envelope (landing <= STEP_FWD of the front edge, lift-off at LIFT_R of the back edge)."""
        Bc = _Body(B.x, B.y, B.h); Bc.vx, Bc.vy, Bc.w = vxt, vyt, wt
        Xl, Yl, Hl = Bc.predict(sw); Xm, Ym, Hm = Bc.predict(sw + duty * T * 0.5); hm = home_world(f, Xm, Ym, Hm); hl = home_world(f, Xl, Yl, Hl)
        oxm, oym = _rot2(hm[0] - hl[0], hm[1] - hl[1], -Hl); E_ = ENV[f[1]]
        cu = K_SCALE[0] * (STEP_FWD * E_["fwd"] - LIFT_R * E_["back"]) / 2
        cy = K_SCALE[0] * (STEP_FWD * E_["lat_out"] - LIFT_R * E_["lat_in"]) / 2 * (1.0 if f[0] == "L" else -1.0)   # + = outwards
        return home_world(f, Xl, Yl, Hl, (cu + oxm, cy + oym))
    def centre(f): E = ENV[f[1]]; return (K_SCALE[0] * (E["fwd"] - E["back"]) / 2, 0.0)
    def home_world(f, X, Y, H, extra=(0.0, 0.0)):
        hx, hy = homes[f][0] + extra[0], homes[f][1] + extra[1]; dx, dy = _rot2(hx, hy, H); return X + dx, Y + dy
    DIAG.clear(); DIAG.update(brake=0, steps=n_steps, brake_by=__import__("collections").Counter())
    for step in range(n_steps):
        tt = t; si = seg_at(tt); kind = script[si][0]
        if tt < ovr_until and kind in ("walk", "sniff_walk"): kind = "turn_haunch"        # no room to walk on: a short turn, then walk again
        if si != seg_i:
            seg_i = si; seg_t0 = tt; kappa_pref = rng.uniform(-0.35, 0.35); turn_dir = rng.choice([-1.0, 1.0]); lap_dir[0] = 0.0
            if kind in ("turn_fore", "turn_haunch"):          # turn towards the side with more room
                tests = [(sd, fits_at(B.x, B.y, B.h + sd * 0.6, margin)) for sd in (-1.0, 1.0)]
                ok = [sd for sd, o in tests if o]; turn_dir = rng.choice(ok) if ok else turn_dir
            if kind == "shift": next_swap = tt
            if kind == "paw": paw_foot = rng.choice(["LF", "RF"])
            if kind == "point": point_foot = rng.choice(["LF", "RF"]); next_swap = tt
            head_base_t = dict(walk=(rng.uniform(8, 22), 0.0, rng.uniform(4, 16)), sniff_walk=(rng.uniform(76, 86), rng.uniform(26, 32), rng.uniform(26, 34)),
                               turn_fore=(rng.uniform(6, 20), 0.0, rng.uniform(4, 16)), turn_haunch=(rng.uniform(6, 20), 0.0, rng.uniform(4, 16)),
                               back=(rng.uniform(14, 28), 0.0, rng.uniform(10, 20)), onspot=(rng.uniform(4, 24), 0.0, rng.uniform(4, 18)),
                               paw=(rng.uniform(28, 42), rng.uniform(4, 10), rng.uniform(12, 22)), shift=(rng.uniform(4, 26), 0.0, rng.uniform(4, 18)),
                               point=(rng.uniform(6, 26), 0.0, rng.uniform(6, 18)))[kind]
            cur_target_head = head_base_t
        # ---- body velocity targets
        Tk = {"walk": Tw, "sniff_walk": Tw * 1.35, "turn_fore": Tw * 1.3, "turn_haunch": Tw * 1.3, "back": Tw * 1.15, "onspot": Tw * 1.5,
              "paw": Tw, "shift": Tw, "point": Tw}[kind]
        vx_t = vy_t = w_t = 0.0
        if kind in ("walk", "sniff_walk"):
            v = v_walk * (0.55 if kind == "sniff_walk" else 1.0)
            if track is not None and step % 3 == 0:            # v0.11m3: follow the lap track; slower on tight arcs (legs' lateral reach)
                kd = lap_kappa(B, 1.3)
                cands = [kd] + [kd + s * k for k in (0.15, 0.3, 0.5, 0.8, 1.1) for s in (1, -1)]
                cands = [kc for kc in cands if abs(kc) <= 1.6]
            elif step % 3 == 0:                                # steering: first curvature whose 1.2 s arc keeps the horse inside
                cands = [kappa_pref] + [s * k for k in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.1) for s in ((1, -1) if kappa_pref >= 0 else (-1, 1))]
            if step % 3 == 0:
                kappa_new = None
                for hor in (1.0, 0.6):                         # 1.0 s look-ahead, then a shorter one
                    for kc in cands:
                        good = True; x_, y_, h_ = B.x, B.y, B.h
                        for k in range(1, 5):
                            h_ += kc * v * hor / 4; dx, dy = _rot2(v * hor / 4, 0, h_); x_ += dx; y_ += dy
                            if k % 2 == 0 and not fits_at(x_, y_, h_, margin, fp_body if track is not None else None): good = False; break
                        if good: kappa_new = kc; break
                    if kappa_new is not None: break
                if kappa_new is None:                          # no room: a short turn on the haunches towards the open side, then walk again
                    ovr_until = tt + rng.uniform(0.9, 1.5); kind = "turn_haunch"; v = 0.0; kappa = 0.0
                    tests = [(sd, fits_at(B.x, B.y, B.h + sd * 0.6, margin)) for sd in (-1.0, 1.0)]
                    ok = [sd for sd, o in tests if o]; turn_dir = rng.choice(ok) if ok else turn_dir
                    cur_target_head = (rng.uniform(6, 20), 0.0, rng.uniform(4, 16))
                else: kappa = kappa_new
            if kind in ("walk", "sniff_walk"):
                if track is not None:                            # pivot about the middle of the hooves, turn rate capped (slow down instead)
                    # fastest speed whose stance sweep (fore-aft v, lateral |w| x lever) fits the used envelope (elliptic: 0.85 of it)
                    st_t = duty * T; v = min(v, 0.85 / math.hypot(st_t / U_X, abs(kappa) * LEVER * st_t / U_Y), LAP_W_MAX / max(abs(kappa), 1e-6))
                    vx_t = v; w_t = kappa * v; vy_t = -w_t * xm
                else: vx_t = v; w_t = kappa * v
        if kind == "turn_fore": w_t = turn_dir * math.radians(42); px_ = (homes["LF"][0] + homes["RF"][0]) / 2; vy_t = -w_t * px_
        if kind == "turn_haunch": w_t = turn_dir * math.radians(38); px_ = (homes["LH"][0] + homes["RH"][0]) / 2; vy_t = -w_t * px_
        if kind == "back":
            vx_t = -v_walk * 0.35
            Bt = _Body(B.x, B.y, B.h); Bt.vx = vx_t
            if not fits_at(*Bt.predict(0.8)): vx_t = 0.0; ovr_stuck = tt + 0.3
        if kind == "onspot": w_t = math.radians(6) * math.sin(2 * math.pi * 0.3 * tt + seg_t0)
        a = dt / 0.35                                            # smooth starts and stops
        B.vx += (vx_t - B.vx) * a; B.vy += (vy_t - B.vy) * a; B.w += (w_t - B.w) * a
        if kind in ("turn_fore", "turn_haunch") and step % 3 == 0:
            Bt = _Body(B.x, B.y, B.h); Bt.vx, Bt.vy, Bt.w = 0.0, vy_t, w_t
            if not fits_at(*Bt.predict(0.5)):
                Bt.vy, Bt.w = -vy_t, -w_t
                if fits_at(*Bt.predict(0.5)): turn_dir = -turn_dir
                else: ovr_stuck = tt + 0.6
        if tt < ovr_stuck: B.w *= 0.5; B.vy *= 0.5; B.vx *= 0.5
        if LEGFIX:                                           # v0.11m2 brake: no body step that pulls a planted hoof out of reach
            for frac in (1.0, 0.5, 0.25, 0.0):
                dx, dy = _rot2(B.vx, B.vy, B.h); Xn, Yn, Hn = B.x + dx * dt * frac, B.y + dy * dt * frac, B.h + B.w * dt * frac
                ws = [(env_r(g, feet[g]["pos"], Xn, Yn, Hn) - max(env_r(g, feet[g]["pos"], B.x, B.y, B.h), BRAKE_R), g)
                      for g in HOOVES if feet[g]["st"] == "stance"] or [(-1.0, "-")]
                worst, worst_f = max(ws)
                if worst <= 0 or frac == 0.0: break
            if frac < 1.0: B.vx *= 0.6; B.vy *= 0.6; B.w *= 0.6; DIAG["brake"] += 1; DIAG["brake_by"][worst_f] += 1
            B.x, B.y, B.h = Xn, Yn, Hn
        else:
            dx, dy = _rot2(B.vx, B.vy, B.h); B.x += dx * dt; B.y += dy * dt; B.h += B.w * dt
        T += (Tk - T) * a; phi_prev = phi; phi += dt / T
        if TRACE: DIAG.setdefault("trace", []).append((round(tt, 3), kind, round(phi % 1, 3), round(B.vx, 3), round(B.w, 3), round(kappa, 2), {g: (feet[g]["st"][:2], round(env_r(g, feet[g]["pos"], B.x, B.y, B.h), 2), tuple(round(v_, 3) for v_ in _rot2(feet[g]["pos"][0] - home_world(g, B.x, B.y, B.h)[0], feet[g]["pos"][1] - home_world(g, B.x, B.y, B.h)[1], -B.h))) for g in HOOVES}))
        gait = GAIT[kind]
        # ---- swing updates (landing)
        for f in HOOVES:
            ft = feet[f]
            if ft["st"] in ("swing", "paw") and tt >= ft["t1"]:
                ft.update(st="stance", pos=list(ft["p1"]), yaw=ft["yaw1"], toe_rest=ft["rest1"])
        # ---- lift-offs
        if gait in ("walk", "diag"):
            ph = WALK_PH if gait == "walk" else DIAG_PH
            for f in HOOVES:
                ft = feet[f]
                if ft["st"] != "stance": continue
                crossed = math.floor(phi - ph[f]) > math.floor(phi_prev - ph[f])
                if WALKLAP and gait == "walk":                   # v0.11m3: a beat that falls while the other fore / hind is in the air waits
                    if crossed: ft["pending"] = tt               # for its landing (at most a third of a cycle), so the walk stays 4-beat
                    if ft.get("pending") is None or tt - ft["pending"] > T / 3: ft["pending"] = None; continue
                    if feet[PAIR[f]]["st"] != "stance" or n_planted() <= 2: continue
                    ft["pending"] = None
                else:
                    if not crossed: continue
                    if gait == "walk" and n_planted() <= 2: continue
                sw = (1 - duty) * T * (0.85 if gait == "diag" else 1.0)
                Xp, Yp, Hp = B.predict(sw + (duty * T * 0.5 if kind in ("walk", "sniff_walk", "back") else 0.0))
                jit = (rng.uniform(-0.04, 0.04), rng.uniform(-0.025, 0.025)) if kind == "onspot" else (0.0, 0.0)
                tgt = home_world(f, Xp, Yp, Hp, jit)
                if LEGFIX:
                    if WALKLAP and kind in ("walk", "sniff_walk"): tgt = walk_target(f, sw, vx_t, vy_t, w_t)
                    else:
                        c_ = centre(f) if kind in ("walk", "sniff_walk") else (0.0, 0.0); tgt = home_world(f, Xp, Yp, Hp, (jit[0] + c_[0], jit[1]))
                    tgt = clamp_target(f, tgt, *B.predict(sw))
                d = math.hypot(tgt[0] - ft["pos"][0], tgt[1] - ft["pos"][1])
                hgt = (lift_f if f[1] == "F" else lift_h) * (0.45 + 0.55 * min(1.0, d / 0.35)) * (0.7 if kind == "onspot" else 1.0)
                lift(f, tt, T, tgt, sw, hgt, flexmul=0.6 + 0.4 * min(1.0, d / 0.35), yaw=Hp)
        elif gait == "paw":
            for f in HOOVES:                                     # square up the others first, then paw
                ft = feet[f]
                if f != paw_foot and ft["st"] == "stance" and n_planted() >= 4:
                    hw = home_world(f, B.x, B.y, B.h)
                    if math.hypot(hw[0] - ft["pos"][0], hw[1] - ft["pos"][1]) > 0.16: lift(f, tt, T, hw, 0.45, lift_f if f[1] == "F" else lift_h, yaw=B.h)
            ft = feet[paw_foot]
            if ft["st"] == "stance" and n_planted() >= 4:
                per = rng.uniform(0.8, 1.1); fwd = rng.uniform(0.18, 0.30)
                if LEGFIX: fwd = min(fwd, 0.7 * K_SCALE[0] * ENV["F"]["fwd"])
                ft.update(st="paw", p0=list(ft["pos"]), t0=tt, t1=tt + per, per=per, fwd=fwd, base=home_world(paw_foot, B.x, B.y, B.h),
                          yaw0=ft["yaw"], yaw1=B.h, rest1=0.0, flex=flex_f, toe=toe_f, h=lift_f * 1.3,
                          p1=list(home_world(paw_foot, B.x, B.y, B.h, (rng.uniform(-0.03, 0.06), 0.0))) + [homes[paw_foot][2]])
        elif gait in ("shift", "point"):
            # front: in "point" one front hoof goes forward and stays; the other squares up
            for f in ("LF", "RF"):
                ft = feet[f]
                if ft["st"] != "stance" or n_planted() < 4: continue
                ex = (rng.uniform(0.2, 0.3), 0.0) if (gait == "point" and f == point_foot) else (0.0, 0.0)
                if LEGFIX: ex = (min(ex[0], 0.66 * K_SCALE[0] * ENV["F"]["fwd"]), 0.0)
                hw = home_world(f, B.x, B.y, B.h, ex)
                if math.hypot(hw[0] - ft["pos"][0], hw[1] - ft["pos"][1]) > (0.12 if ex[0] else 0.18): lift(f, tt, T, hw, 0.5, lift_f, yaw=B.h)
            if tt >= next_swap and all(feet[g]["st"] == "stance" for g in HOOVES):
                other = "RH" if rest_hind == "LH" else "LH"
                if feet[rest_hind]["toe_rest"] > 0:              # swap: the resting hoof comes back flat, then the other one rests
                    lift(rest_hind, tt, T, home_world(rest_hind, B.x, B.y, B.h, (rng.uniform(-0.04, 0.04), 0.0)), 0.45, lift_h * 0.8, toe_rest=0.0, yaw=B.h)
                    rest_hind = other; next_swap = tt + 0.5
                else:
                    sgn = 1.0 if rest_hind == "LH" else -1.0
                    lift(rest_hind, tt, T, home_world(rest_hind, B.x, B.y, B.h, (rng.uniform(0.08, 0.16), -sgn * rng.uniform(0.02, 0.05))), 0.5,
                         lift_h * 0.7, toe_rest=rng.uniform(22, 32), yaw=B.h)
                    next_swap = tt + 0.5 + rng.uniform(1.0, 2.0)
        # safety: any planted hoof far from its home (leg would over-stretch) steps back under the body
        for f in HOOVES:
            ft = feet[f]
            if LEGFIX:                                       # v0.11m2: step before the leg runs out of reach (keep >= 2 hooves planted)
                if ft["st"] != "stance" or n_planted() < 3 or (gait in ("shift", "point") and ft["toe_rest"] > 0): continue
                if WALKLAP and kind in ("walk", "sniff_walk") and feet[PAIR[f]]["st"] != "stance": continue   # v0.11m3: walk: not while the other fore / hind is in the air
                rlim = 0.92 if (gait == "point" and f == point_foot) else (0.93 if (WALKLAP and kind in ("walk", "sniff_walk")) else LIFT_R)
                if WALKLAP and kind in ("walk", "sniff_walk"):
                    if env_r(f, ft["pos"], B.x, B.y, B.h) <= rlim: continue
                    hx_, hy_ = home_world(f, B.x, B.y, B.h); ox_, oy_ = _rot2(ft["pos"][0] - hx_, ft["pos"][1] - hy_, -B.h)
                    E_ = ENV[f[1]]
                    if ox_ > 0 and abs(oy_) / E_["lat_out"] < ox_ / E_["fwd"]: continue      # a hoof ahead: the body walks over it, no re-step

                    sw_ = (1 - duty) * T; hw = clamp_target(f, walk_target(f, sw_, vx_t, vy_t, w_t), *B.predict(sw_))
                    lift(f, tt, T, hw, sw_, lift_f if f[1] == "F" else lift_h, yaw=B.h + w_t * sw_)
                elif env_r(f, ft["pos"], B.x, B.y, B.h) > rlim:
                    sw_ = 0.45; Xp, Yp, Hp = B.predict(sw_ + 0.25); c_ = centre(f) if abs(B.vx) > 0.05 else (0.0, 0.0)
                    hw = clamp_target(f, home_world(f, Xp, Yp, Hp, c_), *B.predict(sw_))
                    lift(f, tt, T, hw, sw_, lift_f if f[1] == "F" else lift_h, yaw=Hp)
                continue
            if ft["st"] == "stance" and n_planted() >= 4 and not (gait in ("shift", "point") and ft["toe_rest"] > 0):
                hw = home_world(f, B.x, B.y, B.h)
                if math.hypot(hw[0] - ft["pos"][0], hw[1] - ft["pos"][1]) > 0.42: lift(f, tt, T, hw, 0.45, lift_f if f[1] == "F" else lift_h, yaw=B.h)
        # ---- body attitude
        sp_ = abs(B.vx) / max(v_walk, 1e-6) + abs(B.w) / math.radians(40) * 0.5; sp_ = min(sp_, 1.0)
        dz_t = -0.012 * sp_ * (0.5 - 0.5 * math.cos(4 * math.pi * phi))
        ry_t = -6.0 * sp_ * math.cos(2 * math.pi * phi); rx_t = 3.0 * sp_ * (0.5 + 0.5 * math.cos(4 * math.pi * phi))
        if gait in ("shift", "point"):
            rh = [g for g in ("LH", "RH") if feet[g]["toe_rest"] > 0 or (feet[g]["st"] == "swing" and feet[g].get("rest1", 0) > 0)]
            if rh: ry_t += (5.0 if rh[0] == "LH" else -5.0); dz_t -= 0.008
        b = dt / 0.25; dz += (dz_t - dz) * b; hips_ry += (ry_t - hips_ry) * b; hips_rx += (rx_t - hips_rx) * b
        # ---- head base (smooth blend between activities)
        for k_, v_ in zip(("np", "sp", "hp"), cur_target_head): head_base[k_] += (v_ - head_base[k_]) * min(1.0, dt / HEAD_TAU)
        # ---- sample
        while wi < len(want) and want[wi][0] <= tt + 1e-9:
            ts, typ, i = want[wi]; wi += 1
            fr = _frame(tt, B, feet, homes, head_base, nz, ear_fast, head_events, swishes, phi, sp_, dz, hips_rx, hips_ry, kind, cam_xy)
            (frames if typ == "f" else prevs).append((i, fr))
        t += dt
    if len(frames) < nframes or len(prevs) < nframes: return None
    frames = [f for _i, f in sorted(frames, key=lambda x: x[0])]; prevs = [f for _i, f in sorted(prevs, key=lambda x: x[0])]
    for fr in frames:
        if not fits_at(*fr["body"], margin - 0.05, fp_body): return None
    if track is not None: P["lap_track_D"] = track["D"]; P["lap_track_len"] = round(track["L"], 2)
    return dict(frames=frames, prev=prevs, script=[[k, round(d, 2)] for k, d in script], params=P)


def _frame(tt, B, feet, homes, hb, nz, ef, events, swishes, phi, sp_, dz, hrx, hry, kind, cam_xy):
    """Snapshot of the planner state as a frame dict (everything in world metres / degrees)."""
    F = {}
    for f in HOOVES:
        ft = feet[f]
        if ft["st"] == "stance":
            rest = ft["toe_rest"]; rock = 5.0 * math.sin(2 * math.pi * 0.8 * tt + (0.0 if f == "LH" else 1.7)) if rest > 0 else 0.0
            F[f] = dict(T=tuple(ft["pos"]), yaw=ft["yaw"], flex=rest + rock if rest > 0 else 0.0, toe=-0.4 * (rest + rock) if rest > 0 else 0.0,
                        planted=rest <= 0, toe_rest=rest > 0, phase="stance")
        elif ft["st"] == "swing":
            u = (tt - ft["t0"]) / max(ft["t1"] - ft["t0"], 1e-6); u = min(max(u, 0.0), 1.0); w = _ss(u)
            x = ft["p0"][0] + (ft["p1"][0] - ft["p0"][0]) * w; y = ft["p0"][1] + (ft["p1"][1] - ft["p0"][1]) * w
            z = ft["p0"][2] + (ft["p1"][2] - ft["p0"][2]) * u + ft["h"] * math.sin(math.pi * u) ** 1.2
            fl = ft["flex"] * math.sin(math.pi * u ** 0.8); r1 = ft.get("rest1", 0.0)
            F[f] = dict(T=(x, y, z), yaw=ft["yaw0"] + (ft["yaw1"] - ft["yaw0"]) * w, flex=fl + r1 * w, toe=ft["toe"] * math.sin(math.pi * u), planted=False,
                        toe_rest=r1 > 0 and u > 0.85, phase="swing")
        else:                                                    # paw: lift and reach forward, scrape back along the floor, return
            u = (tt - ft["t0"]) / ft["per"]; u = min(max(u, 0.0), 1.0); bx, by = ft["base"]; c, s = math.cos(ft["yaw1"]), math.sin(ft["yaw1"])
            if u < 0.35: w = _ss(u / 0.35); fwd = ft["fwd"] * w; z = ft["h"] * math.sin(math.pi * min(1.0, u / 0.35 * 0.85))
            elif u < 0.75: w = _ss((u - 0.35) / 0.4); fwd = ft["fwd"] * (1 - w) - 0.08 * w; z = 0.012 + 0.03 * (1 - w) * (1 - w)
            else: w = _ss((u - 0.75) / 0.25); fwd = -0.08 * (1 - w) + (ft["p1"][0] - bx) * c * w + (ft["p1"][1] - by) * s * w; z = 0.05 * math.sin(math.pi * w)
            x0, y0 = (ft["p0"][0], ft["p0"][1]) if u < 0.35 else (bx, by)
            if u < 0.35: x = x0 + (bx + fwd * c - x0) * w; y = y0 + (by + fwd * s - y0) * w
            else: x = bx + fwd * c; y = by + fwd * s
            F[f] = dict(T=(x, y, homes[f][2] + z), yaw=ft["yaw1"], flex=ft["flex"] * (0.8 if u < 0.35 else 0.35), toe=ft["toe"] * (0.8 if u < 0.35 else 0.2),
                        planted=False, toe_rest=False, phase="paw")
    # head layer
    np_ = hb["np"] + 5.0 * nz["np"](tt); ny = 16.0 * nz["ny"](tt); hp = hb["hp"] + 7.0 * nz["hp"](tt); hy = 6.0 * nz["hy"](tt)
    if kind in ("walk", "sniff_walk", "turn_fore", "turn_haunch", "back"): np_ += 3.0 * sp_ * math.sin(4 * math.pi * phi + 0.6)   # head nod, twice per stride
    for t0, t1, ek, val in events:
        if t0 <= tt <= t1:
            e = math.sin(math.pi * (tt - t0) / (t1 - t0)) ** 0.7
            if ek == "look_side": ny += (val - ny) * e; hy += 8.0 * math.copysign(1, val) * e
            elif ek == "look_cam" and cam_xy is not None:
                a = math.degrees(math.atan2(cam_xy[1] - B.y, cam_xy[0] - B.x) - B.h); a = (a + 180) % 360 - 180
                a = max(-42.0, min(42.0, a)); ny += (a - ny) * e; np_ += (-6.0 - np_) * 0.4 * e
            elif ek == "lower" and kind not in ("sniff_walk",): np_ += (70.0 - np_) * e * 0.8; hp += (24.0 - hp) * e * 0.6
            elif ek == "look_cam": ny += (val - ny) * e
    if kind in ("shift", "point") and nz["tl"](tt * 0.5) > 0.55: ny += math.copysign(1, nz["ty"](tt)) * 14.0       # glances to the flank
    ny = max(-44.0, min(44.0, ny)); hy = max(-14.0, min(14.0, hy))
    sp = hb["sp"] if np_ > 50 else hb["sp"] * max(0.0, (np_ - 30) / 20)
    P = {"neck": (np_ - sp, 0, ny), "head": (max(hp, 2.0), 0, hy), "spine_fk.006": (sp, 0, 0),
         "ear.L": (0, 0, 22.0 * nz["el"](tt) + 10.0 * ef["el"](tt)), "ear.R": (0, 0, 22.0 * nz["er"](tt) + 10.0 * ef["er"](tt))}
    if kind == "sniff_walk" or np_ > 60: P["jaw"] = (0.8 + 0.8 * math.sin(2 * math.pi * 2.2 * tt), 0, 0)   # small chewing, mouth stays closed
    tz = 1.6 * nz["tz"](tt) + 0.8 * sp_ * math.sin(2 * math.pi * phi); tl = 0.6 + 0.6 * (nz["tl"](tt) + 1)
    for t0, t1, a in swishes:
        if t0 <= tt <= t1: u = (tt - t0) / (t1 - t0); tz += a * math.sin(2 * math.pi * u) * math.sin(math.pi * u)
    P["tail_master.001"] = (tl, 0, tz)
    P["hips"] = (hrx, hry, 0)
    beh, moving = ACT[kind]
    support = sum(1 for f in HOOVES if F[f]["phase"] == "stance")
    return dict(t=round(tt, 4), body=(B.x, B.y, B.h), dz=dz, feet=F, P=P, activity=kind, behaviour=beh, moving=moving, support=support)


# ------------------------------------------------------------------------------------------------------- Blender side
def _G(inf, X, Y, H):
    from mathutils import Matrix
    import nocta_synth as ns
    s = inf["s0"]; a = inf["aniso"]
    return (Matrix.Translation((X, Y, 0)) @ Matrix.Rotation(H + math.pi / 2, 4, 'Z') @ Matrix.Diagonal((s * a[0], s * a[1], s * a[2], 1)) @
            Matrix.Translation((0, ns.RIG_CENTRE_Y, 0)))


def setup(name):
    """After build_horse_rig (and its look): hoof homes in the body frame, the vertices of each hoof (sole tests) and the rest footprint."""
    import bpy, nocta_synth as ns
    inf = ns.INFO[name]; rig = bpy.data.objects[inf["rig"]]; me = bpy.data.objects[name]
    # footprint for the wall test: union of the rest pose and the head swung far left / right / down (incl. hair; body frame = world here)
    xs = []
    for P in ({}, {"neck": (10, 0, 44)}, {"neck": (10, 0, -44)}, {"neck": (80, 0, 30), "spine_fk.006": (30, 0, 0), "head": (30, 0, 0)},
              {"neck": (80, 0, -30), "spine_fk.006": (30, 0, 0), "head": (30, 0, 0)}, {"tail_master.001": (2, 0, 7)}, {"tail_master.001": (2, 0, -7)}):
        ns.pose_horse_rig(name, P, (0.0, 0.0), 0.0); xy = np.asarray(inf["xy"]); xs.append(xy[np.random.default_rng(len(xs)).choice(len(xy), min(len(xy), 300), replace=False)])
    foot2d = np.concatenate(xs)
    for pb, prop, i, v in inf.pop("dirty", ()): getattr(pb, prop)[i] = v
    ns.apply_pose(rig, {"_ik": True}); rig.matrix_world = _G(inf, 0.0, 0.0, 0.0); bpy.context.view_layer.update()
    co, ev, m = ns._eval_mesh(me); ev.to_mesh_clear()
    homes, sel = {}, {}
    for f in HOOVES:
        h = rig.matrix_world @ rig.pose.bones[IK[f]].bone.head_local; homes[f] = (h.x, h.y, h.z)
        sel[f] = np.where((np.hypot(co[:, 0] - h.x, co[:, 1] - h.y) < 0.13 * inf["s0"] / 0.8626) & (co[:, 2] < 0.12))[0]
    inf["motion"] = dict(homes=homes, sel=sel, sole0={f: float(co[sel[f], 2].min()) for f in HOOVES})
    K_SCALE[0] = inf["s0"] / 0.8626
    if LEGFIX:                                               # v0.11m2: rest lengths of the leg chains (armature units) for _legfix
        pb = rig.pose.bones; L = {}
        for s_ in "LR":
            L["F" + s_] = dict(chain=pb[f"DEF-upper_arm.{s_}"].bone.length * 2 + pb[f"DEF-forearm.{s_}"].bone.length * 2,
                               cannon=(pb[f"forefoot_heel_ik.{s_}"].bone.tail_local - pb[f"forefoot_heel_ik.{s_}"].bone.head_local).length)
            L["H" + s_] = dict(rest=(pb[f"DEF-thigh.{s_}"].bone.head_local - pb[f"MCH-thigh_ik2_target.{s_}"].bone.head_local).length)
            L["F" + s_]["rest_dy"] = (pb[f"forefoot_heel_ik.{s_}"].bone.head_local - pb[f"DEF-upper_arm.{s_}"].bone.head_local).y
            bb = rig.data.bones; fa = bb[f"DEF-forearm.{s_}.001"].tail_local - bb[f"DEF-forearm.{s_}"].head_local; cn = bb[f"DEF-forefoot.{s_}.001"].tail_local - bb[f"DEF-forefoot.{s_}"].head_local
            fa.x = 0.0; cn.x = 0.0; L["F" + s_]["c0"] = math.degrees(math.atan2(fa.cross(cn).x, fa.dot(cn)))   # carpus angle at rest
            a_ = pb[f"forefoot_heel_ik.{s_}"].bone.tail_local - pb[f"forefoot_heel_ik.{s_}"].bone.head_local
            b_ = pb[f"DEF-upper_arm.{s_}"].bone.head_local - pb[f"forefoot_heel_ik.{s_}"].bone.head_local; a_.x = 0.0; b_.x = 0.0
            L["F" + s_]["col0"] = math.degrees(math.atan2(a_.cross(b_).x, a_.dot(b_)))   # cannon vs fetlock->shoulder line at rest
        L["lever"] = abs(pb["DEF-upper_arm.L"].bone.head_local.y - pb["torso"].bone.head_local.y)
        inf["motion"]["legs"] = L
    return homes, foot2d


def _apply(name, fr):
    import bpy, nocta_synth as ns
    from mathutils import Vector
    inf = ns.INFO[name]; rig = bpy.data.objects[inf["rig"]]
    for pb, prop, i, v in inf.pop("dirty", ()): getattr(pb, prop)[i] = v
    P = dict(fr["P"]); P["_ik"] = True; ns.apply_pose(rig, P)
    rig.matrix_world = _G(inf, *fr["body"]); s = inf["s0"] * inf["aniso"][2]
    rig.pose.bones["torso"].location = (0.0, 0.0, fr["dz"] / s)
    bpy.context.view_layer.update(); Mi = rig.matrix_world.inverted()
    for f in HOOVES:
        ft = fr["feet"][f]; pb = rig.pose.bones[IK[f]]
        pb.location = Mi @ Vector(ft["T"]) - pb.bone.head_local
        ns._rot(rig, IK[f], ft["flex"], 0, math.degrees(ft["yaw"] - fr["body"][2])); ns._rot(rig, TOE[f], ft["toe"], 0, 0)
    bpy.context.view_layer.update()
    if LEGFIX: _legfix(rig, inf, fr, s)


FORE_SLACK, HIND_SLACK, MAX_DROP = 0.997, 0.008, 0.045     # v0.11m2: fore chain may reach 99.7 % of its length; hind hip-fetlock 8 mm past rest
SCAP_K, SCAP_MAX = 60.0, 14.0                               # scapula retraction: degrees per metre of the fore hoof behind its rest place, cap


def _legfix(rig, inf, fr, s):
    """v0.11m2 rigid-bone legs (armature units inside; s = metres per armature unit, vertical).
    1) Scapula: a fore hoof behind the point of shoulder rotates the scapula back (the joint goes back and down, like retraction in a real
       walk), so the column reaches it without stretching.
    2) Trunk: the front end (withers) and the hind end (croup) drop just enough that every planted leg reaches its hoof (inverted-pendulum
       vertical motion: lowest when the hooves are far from under the body); front and hind are separated by a small trunk pitch.
    3) A planted fore limb is a straight column: the cannon is turned about the coffin joint (the hoof stays flat) to point at the point
       of shoulder, so the carpus neither buckles forward nor bends back. (The rig's own helper, a damped track on MCH-forefoot_track, is
       off: see nocta_synth.load_rig_horse.)"""
    import bpy, nocta_synth as ns
    pb = rig.pose.bones; L = inf["motion"]["legs"]; base_z = fr["dz"] / s; lever = L["lever"]
    toe = {f: fr["feet"][f]["toe"] for f in HOOVES}; d_f = d_h = 0.0; mx = MAX_DROP / s
    for f in ("LF", "RF"):                                   # 1) scapula
        s_ = f[0]; off = (pb[f"forefoot_heel_ik.{s_}"].head - pb[f"DEF-upper_arm.{s_}"].head).y - L["F" + s_]["rest_dy"]
        ns._rot(rig, f"shoulder.{s_}", max(0.0, min(SCAP_MAX, SCAP_K * off * s)), 0, 0)
    bpy.context.view_layer.update()
    for _it in range(4):
        need = dict(F=0.0, H=0.0)
        for f in HOOVES:
            s_ = f[0]
            if not (fr["feet"][f]["planted"] or fr["feet"][f]["toe_rest"] or WALKLAP): continue   # v0.11m2: weight-bearing legs lower the trunk;
            # v0.11m3: swinging legs too (with their lifted hoof), so the withers do not jump up at lift-off and a just-lifted hoof stays in reach
            if f[1] == "F":
                S = pb[f"DEF-upper_arm.{s_}"].head; F = pb[f"forefoot_heel_ik.{s_}"].head; lmax = L["F" + s_]["chain"] * FORE_SLACK + L["F" + s_]["cannon"]
            else:
                S = pb[f"DEF-thigh.{s_}"].head; F = pb[f"MCH-thigh_ik2_target.{s_}"].head; lmax = L["H" + s_]["rest"] + HIND_SLACK / s
            v = S - F; h2 = lmax * lmax - v.x * v.x - v.y * v.y
            n_ = (v.z - math.sqrt(h2)) if h2 > 0 else mx
            need[f[1]] = max(need[f[1]], n_)
        d_f = min(max(d_f + need["F"], 0.0), mx); d_h = min(max(d_h + need["H"], 0.0), mx)
        pb["torso"].location = (0.0, 0.0, base_z - d_h)       # 2) trunk: croup drop by translation, withers by pitch about the torso pivot
        ns._rot(rig, "torso", math.degrees(math.atan2(d_f - d_h, lever)), 0, 0)
        for f in ("LF", "RF"):                               # 3) fore column: planted = straight; swinging = never hyper-extended
            ft = fr["feet"][f]; s_ = f[0]
            for _k in range(2):
                bpy.context.view_layer.update()
                if not (ft["planted"] or ft["toe_rest"]):
                    fa = pb[f"DEF-forearm.{s_}.001"].tail - pb[f"DEF-forearm.{s_}"].head; cn = pb[f"DEF-forefoot.{s_}.001"].tail - pb[f"DEF-forefoot.{s_}"].head
                    fa.x = 0.0; cn.x = 0.0
                    if math.degrees(math.atan2(fa.cross(cn).x, fa.dot(cn))) - L["F" + s_]["c0"] >= -1.0: break      # flexed carpus: leave it
                S = pb[f"DEF-upper_arm.{s_}"].head; F = pb[f"forefoot_heel_ik.{s_}"].head; Cd = pb[f"forefoot_heel_ik.{s_}"].tail
                a_, b_ = Cd - F, S - F; a_.x = 0.0; b_.x = 0.0
                d_ = math.degrees(math.atan2(a_.cross(b_).x, a_.dot(b_))) - L["F" + s_]["col0"]
                if abs(d_) < 0.3: break
                toe[f] += d_; ns._rot(rig, TOE[f], toe[f], 0, 0)
        bpy.context.view_layer.update()
        if max(need.values()) < 2e-4 / s and _it: break
    if WALKLAP:                                              # 4) v0.11m3: a swinging hoof still out of reach (trunk drop capped) is pulled
        for f in HOOVES:                                     #    towards the shoulder / hip, so the leg never over-extends in the air
            ft = fr["feet"][f]; s_ = f[0]
            if ft["planted"] or ft["toe_rest"]: continue
            for _k in range(3):
                if f[1] == "F": S = pb[f"DEF-upper_arm.{s_}"].head; F = pb[f"forefoot_heel_ik.{s_}"].head; lmax = 0.99 * (L["F" + s_]["chain"] * FORE_SLACK + L["F" + s_]["cannon"])
                else: S = pb[f"DEF-thigh.{s_}"].head; F = pb[f"MCH-thigh_ik2_target.{s_}"].head; lmax = L["H" + s_]["rest"]
                v = F - S; d = v.length
                if d <= lmax: break
                pb[IK[f]].location = pb[IK[f]].location + v * (lmax / d - 1.0) * 1.01
                bpy.context.view_layer.update()
    inf["motion"]["last_drop"] = (round(d_f * s, 4), round(d_h * s, 4))


def _soles(name, co):
    inf = __import__("nocta_synth").INFO[name]; sel = inf["motion"]["sel"]; out = {}
    for f in HOOVES:
        c = co[sel[f]]; z0 = float(c[:, 2].min()); low = c[c[:, 2] < z0 + 0.012]
        out[f] = dict(z=z0, xy=(float(c[:, 0].mean()), float(c[:, 1].mean())), low_xy=(float(low[:, 0].mean()), float(low[:, 1].mean())))
    return out


def pose_frame(name, fr, prev=None):
    """Pose the horse for a planned frame (prev = the plan 0.1 s earlier, for the hair lag). Toe-resting hooves are lowered / raised so that
    the toe touches the floor. Returns (K, soles): the 22 world key points and per hoof the lowest sole point z and the hoof centre xy."""
    import bpy, nocta_synth as ns
    inf = ns.INFO[name]; me = bpy.data.objects[name]; H = inf.get("hair")
    Mp = None
    if H and prev is not None: _apply(name, prev); Mp = ns.bone_mats_of(name)
    _apply(name, fr)
    s0 = inf["motion"]["sole0"]
    for _it in range(2):                                         # contact lock: a weight-bearing or toe-resting hoof touches the floor exactly
        co, ev, m = ns._eval_mesh(me); ev.to_mesh_clear(); so = _soles(name, co); fix = False   # (the IK leg can tilt the hoof a little when the
        for f in HOOVES:                                                                         # body sinks / rolls); a swinging hoof never dips under it
            ft = fr["feet"][f]; dzf = 0.0
            if ft["planted"] or ft["toe_rest"]: dzf = s0[f] - so[f]["z"]
            elif so[f]["z"] < s0[f]: dzf = s0[f] - so[f]["z"]
            if abs(dzf) > 0.002: T = ft["T"]; ft["T"] = (T[0], T[1], T[2] + dzf); fix = True
        if not fix: break
        _apply(name, fr)
    if H: H.update(ns.bone_mats_of(name), Mp)
    K, G = ns.rig_keypoints(name)
    co, ev, m = ns._eval_mesh(me); ev.to_mesh_clear(); inf["groups"] = G
    pts = np.concatenate([co[:, :2], inf["hair_pts"][:, :2]]); inf["extent"] = float(np.abs(pts).max()) + 0.02; inf["xy"] = pts
    return K, _soles(name, co)
