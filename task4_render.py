"""Task 4 renders: close-ups of the horse in daylight (head, flank, legs) with timing.
   python task4_render.py closeups <out_dir> [--look bay|chestnut|grey|black] [--state NAME] [--w 960 --h 720 --samples 48]
Writes <out_dir>/closeup_<view>.png and <out_dir>/closeups_times.json."""
import sys, os, random, time, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import nocta_synth as ns, variety as vr, coats, bpy
from PIL import Image

VIEWS = ["head_3q", "head_side", "flank", "neck_shoulder", "front_legs", "hind_legs"]

def make_look(kind="bay", seed=7, state=None):
    lk = vr.horse_look(random.Random(seed), coat=kind, pattern="none", face="star", legs={"fl": "none", "fr": "none", "hl": "pastern", "hr": "none"})
    lk.update(rug=None, tone=1.0, scale=1.0, aniso=(1, 1, 1), mane=1.0, tail=1.0, mane_style="natural", tail_style="natural", mane_density=1.0, tail_density=1.0,
              hoof_light=["hl"], sheen=0.6, dorsal=None)
    if state is not None:
        import fur; lk["state"] = fur.sample_state(random.Random(3), force=state) if isinstance(state, str) else state
    return lk

def cam_for(view, K):
    P = lambda n: np.array(K[n][:]); up = np.array([0, 0, 1.0])
    fwd = P("nose") - (P("l_eye") + P("r_eye")) / 2; fwd[2] = 0; fwd /= np.linalg.norm(fwd); left = np.cross(up, fwd)
    if view == "head_3q": tg = (P("nose") + P("l_eye")) / 2; cp = tg + fwd * 0.85 + left * 0.5 + up * 0.12; fov = 26
    elif view == "head_side": tg = (P("nose") + P("l_eye")) / 2; cp = tg + left * 1.15 + fwd * 0.1; fov = 26
    elif view == "flank": tg = (P("l_shoulder") + P("l_stifle")) / 2 + up * 0.02; cp = tg + left * 1.5 + fwd * 0.05; fov = 34
    elif view == "neck_shoulder": tg = (P("neck") + P("l_shoulder")) / 2 + up * 0.05; cp = tg + left * 1.3 + fwd * 0.35; fov = 34
    elif view == "front_legs": tg = (P("l_carpus") + P("l_front_hoof")) / 2; cp = tg + left * 1.15 + fwd * 0.25; fov = 30
    elif view == "hind_legs": tg = (P("l_hock") + P("l_hind_hoof")) / 2 + up * 0.05; cp = tg + left * 1.2 - fwd * 0.3; fov = 32
    return tuple(cp), tuple(tg), fov

def scene(look, view, W=960, H=720, samples=48, sun=(0.9, 0.35, 1.2), pose_seed=5, night=False, yaw=0.5):
    coats.IR = night
    ns.set_resolution(W, H); sc = ns.reset(); ns.set_resolution(W, H); sc.render.resolution_x, sc.render.resolution_y = W, H; sc.cycles.samples = samples
    if night: ns.set_world(sc, (0, 0, 0), 0.0); fm = ns.mat("f", (0.04, 0.04, 0.04), 1.0)
    else:
        ns.set_world(sc, (0.62, 0.74, 1.0), 0.8); fm = ns.mat("f", (0.50, 0.42, 0.30), 0.95)
        ld = bpy.data.lights.new("sun", 'SUN'); ld.energy = 3.5; ld.angle = 0.02; lo = ns.link(bpy.data.objects.new("sun", ld)); lo.rotation_euler = sun
    ns.box("f", (14, 14, .1), (0, 0, -.05), fm)
    t0 = time.time()
    h = ns.build_horse_rig("horse", scale=look["scale"], coat=look["coat"], rug=look["rug"], look=look)
    K = ns.pose_horse_rig(h, ns.pose_dict("standing", random.Random(pose_seed)), (0, 0), yaw)
    t_build = time.time() - t0
    cp, tg, fov = cam_for(view, K)
    if night:
        ld = bpy.data.lights.new("ir", 'POINT'); ld.energy = 700; ld.shadow_soft_size = 0.05; lo = ns.link(bpy.data.objects.new("ir", ld)); lo.location = cp
    ns.make_camera(sc, cp, tg, model="rectilinear", fov_deg=fov)
    return sc, h, K, t_build

def render_view(look, view, path, **kw):
    sc, h, K, tb = scene(look, view, **kw); t0 = time.time(); ns.render(sc, path); tr = time.time() - t0
    return dict(view=view, build_s=round(tb, 2), render_s=round(tr, 2))

if __name__ == "__main__":
    mode = sys.argv[1]; out = sys.argv[2]; os.makedirs(out, exist_ok=True); a = sys.argv[3:]
    opt = {a[i]: a[i + 1] for i in range(0, len(a) - 1, 2)}
    look = make_look(opt.get("--look", "bay"), state=opt.get("--state"))
    kw = dict(W=int(opt.get("--w", 960)), H=int(opt.get("--h", 720)), samples=int(opt.get("--samples", 48)))
    res = []
    for v in (opt["--views"].split(",") if "--views" in opt else VIEWS):
        r = render_view(look, v, f"{out}/closeup_{v}.png", **kw); res.append(r); print(r, flush=True)
    json.dump(res, open(f"{out}/closeups_times.json", "w"), indent=1)
