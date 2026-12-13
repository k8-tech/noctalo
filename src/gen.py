"""Generate labelled frames.
Stills: python3 gen.py <out_dir> <n_frames> <seed> [rig|procedural]
Clips:  python3 gen.py <out_dir> <n_clips> <seed> --clip <name|all> [--fps 10]
        a clip is a sequence of frames of one scene (same stall, camera, light, horse) at the given frame rate; names are the
        keys of nocta_synth.CLIPS (stand, eat, drink, walk, lie_down, lying_sternal, lying_lateral, roll, get_up, head_shake,
        tail_swish, paw, kick, flank_watch); "all" cycles through them. Clips need the rigged horse.
Output: images/train (zone-masked, what the model sees), raw/train (before masking), masks/train,
labels/train (YOLO pose, target-stall horse only; points in the painted area are v=1), overlay (labels drawn on the raw frame),
meta_<seed>.json for stills; for clips meta_clips_<seed>.json (one entry per frame) and clips/<clip id>.json (posture and actions
of the clip, frame rate, list of its frames).
Partial views (crops.py, task 6): `--features all,stalls,crops [--crop-share 0.3]`: that share of the frames shows only a part of the horse, in six kinds
in turn (frame_edge, wall, human, other_horse, close_camera, zone_edge). Reject statistics per kind go to <out>/crop_stats.json.
truth/<frame>.json (every frame): true pixel coordinates of all 22 points, also outside the frame, and why each one is not visible.
CHECK_BBOX=1 also renders a pixel-accurate reference box per frame and stores the difference in the meta file.
Stall presets (stalls.py, 25 templates): `--features all,stalls`, share of preset scenes `--stall-share F` (default 0.5), forced `--stall-preset N|all`.
CHECK_VIS=1 also renders a marker pass (a glowing sphere at each point, everything else black) into markers/ and stores, per point,
the label's v, the marker pixels seen and the marker pixels with nothing in the way."""
import sys, os, math, random, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nocta_synth as ns, bpy, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
argv = sys.argv[1:]; opt = {}
for key in ("--clip", "--fps", "--features", "--stall-share", "--stall-preset", "--light", "--crop-share", "--pose-source", "--lighting", "--plan", "--series", "--clean", "--natural",
            "--cctv", "--dry", "--motion", "--mild"):
    if key in argv: j = argv.index(key); opt[key] = argv[j + 1]; del argv[j:j + 2]
out, n, seed = argv[0], int(argv[1]), int(argv[2])
def RNG(stream, *k):
    """Independent random stream per (seed, stream, k...): seeded from a string (sha512 in Python's random), so seed 1 try 1001 is no longer
    seed 2 try 1 (0.8 used seed * 1000 + tries and seed * 31 + i, which overlap between neighbouring seeds)."""
    return random.Random(f"noctalo:{seed}:{stream}:" + ":".join(str(x) for x in k))
CCTV = opt.get("--cctv") == "1"                                 # CCTV camera profile (0.9): building-fixed camera, barrel lens, IR-heavy light shares, calibrated degradation
if CCTV and os.environ.get("NOCTA_REAL_SCENE") is None: os.environ["NOCTA_REAL_SCENE"] = "1"   # v0.10: realistic stalls with the CCTV profile (NOCTA_REAL_SCENE=0 turns it off)
DRY = opt.get("--dry") == "1"
MILD = opt.get("--mild") == "1" or os.environ.get("NOCTA_MILD") == "1"   # v0.11m mild CCTV degradation (cctv_degrade.MILD)                                   # geometry dry run: scene, horse and labels (vertex box), no render and no images
import provenance; provenance.write_env(out, seed, sys.argv)
MODEL = argv[3] if len(argv) > 3 else ns.HORSE_MODEL      # horse model: "rig" (default) or "procedural"
CLIP = opt.get("--clip"); FPS = float(opt.get("--fps", 10))
ALL_FEATURES = ("cams", "tex", "interior", "horses", "light")
EXTRA_FEATURES = ("stalls", "crops")                                    # opt-in: `--features all,stalls`; plain `all` keeps the 0.6 behaviour
FEATURES = set()
for f_ in opt.get("--features", "all").split(","):
    if f_ == "all": FEATURES |= set(ALL_FEATURES)
    elif f_ and f_ != "none": FEATURES.add(f_)
import variety as vr
import posecheck, behaviour
if opt.get("--natural") == "1": os.environ["NOCTA_NATURAL"] = "1"
if opt.get("--natural") == "1": vr.ASPECTS = {"4:3": (1440, 1080), "16:9": (1920, 1080)}     # natural mode: full HD, like the real camera
assert FEATURES <= set(ALL_FEATURES) | set(EXTRA_FEATURES), FEATURES
STALL_PRESET = opt.get("--stall-preset"); STALL_SHARE = 1.0 if STALL_PRESET else float(opt.get("--stall-share", 0.5))
POSE_MIX = opt.get("--pose-source", "kinds") == "mix"           # stills: poses2 sampler and snapshots of the 14 clips instead of the 5 static kinds
if POSE_MIX:
    assert MODEL == "rig" and not CLIP, "--pose-source mix needs the rigged horse and stills"
    from poses2 import sampler as p2s
    from poses2.rig_map import to_rig as p2_to_rig
CUR_POSE = {}
LIGHTING = opt.get("--lighting") == "1"                          # task 5: the 20 light presets and the camera sensor model of lighting.py instead of the old light modes + camera_effects
PLAN = json.load(open(opt["--plan"])) if "--plan" in opt else None   # balanced plan: one dict per frame number (stall, light, coat, base pose); keeps every variant in the dataset
PL = {}                                                         # plan entry of the frame being built
if opt.get("--clean") == "1": os.environ["NOCTA_CLEAN"] = "1"      # reference frames: no camera noise, glare, blur, JPEG, overlay (lighting.CLEAN)
NATURAL = opt.get("--natural") == "1"                           # natural standing horse: natural coats, no rug / pattern / person / neighbour, side camera, horse whole in the frame
NAT_COATS = dict(bay=26, bay_dark=11, bay_light=6, chestnut_dark=7, chestnut_light=5, karak=6, black=5, buckskin=3, grey_light=16, grey_flea=10, grey_dapple=5)
if NATURAL:                                                     # grey coats a little deeper: the near-white albedo burns out under the open sky
    import coats as _cn
    for _k in ("grey_light", "grey_flea", "grey_dapple"):
        for _p in ("body", "points", "hair"): _cn.COATS[_k][_p] = tuple(v * 0.68 for v in _cn.COATS[_k][_p][:3]) + tuple(_cn.COATS[_k][_p][3:])
NAT_POSES = dict(stand_straight=9, stand_rest_hind=8, stand_head_left=6, stand_head_right=6, stand_head_high=7, head_low=8, stride_stand=8,
                 eat_floor=12, graze_stride=14, over_front=11, over_front_turn=8)      # natural mode: poses seen on the real frames
LCTX = {}                                                       # lighting context of the frame: camera model P for develop(), ctx for clear_lights
FOCUS = [None]; PERSON = [None]
if LIGHTING: import lighting as lt
def pick_pose(prng, base=None, clip=None):
    """Pose of the frame: a poses2 base pose (stand / eat / lie / trans / unstable groups, checked for balance and self-intersection) or a moment
    of one of the 14 action clips. A plan names one of them (base=... or clip=...); without a plan half and half. (0.8 bug: with --plan every
    entry had a base, so clips were never used; make_plan 0.9 gives a share of the entries a clip instead.)
    Returns dict(src, label, lying, apply(horse, loc, yaw) -> K, info) or None."""
    if base or (not clip and prng.random() < 0.5):
        for _ in range(60):
            f_, mm, bad, rec = p2s.sample_one(prng, yaw=0.0, base=base, **(dict(p_interp=0.0, scale=0.5) if NATURAL else {}))
            if not bad: break
        else: return None
        rp = p2_to_rig(rec["dofs"], mm)
        if NATURAL: rp["tail_master.001"] = (prng.uniform(-2, 2), 0, rp["tail_master.001"][2] * 0.4)      # the tail hangs
        if NATURAL and rec["base"] in ("eat_floor", "graze_stride"):      # muzzle down at the floor: the neck angles of the model's own eating pose
            rp["spine_fk.006"] = (36, 0, 0); rp["neck"] = (prng.uniform(86, 92), 0, rp["neck"][2]); rp["head"] = (prng.uniform(24, 34), rp["head"][1], rp["head"][2])
        return dict(src="poses2", label=rec["base"] + (f"~{rec['other']}" if rec["other"] else ""), lying=rec["group"] in ("lie", "trans"),
                    apply=lambda h, loc, yaw: ns.pose_horse_rig(h, rp, loc, yaw), info=dict(base=rec["base"], other=rec["other"], t=rec["t"], mirrored=rec["mirrored"], group=rec["group"]))
    clip = clip or prng.choice(list(ns.CLIPS)); dur, _fn, posture, actions = ns.CLIPS[clip]; t = prng.uniform(0, dur)
    def ap(h, loc, yaw):
        P, ovl = ns.clip_pose(h, clip, t); return ns.pose_horse_rig(h, P, loc, yaw, overlay=ovl, prev=ns.clip_pose(h, clip, max(0.0, t - 0.1)))
    return dict(src="clip", label=f"clip:{clip}", lying=posture != "standing", apply=ap, info=dict(clip=clip, t=round(t, 2), posture=posture, actions=actions))
CROPS = "crops" in FEATURES; CROP_SHARE = float(opt.get("--crop-share", 0.3))
if CROPS:
    import crops as cr
    assert MODEL == "rig" and not CLIP, "crops need the rigged horse and stills"
STALL = [None]                                                  # the preset stall of the frame being built (stalls.Stall), None = the old square stall
if "stalls" in FEATURES:
    assert {"cams", "horses", "light"} <= FEATURES, "stalls need the cams, horses and light features"
    import stalls as sl
for d in ("images/train", "raw/train", "masks/train", "labels/train", "overlay", "truth") + (("markers",) if os.environ.get("CHECK_VIS") in ("1", "crop") else ()) \
        + (("clips",) if (CLIP or "--series" in opt or "--motion" in opt) else ()):
    os.makedirs(f"{out}/{d}", exist_ok=True)
SK = [(2,0),(2,1),(0,1),(0,17),(1,18),(17,3),(18,3),(2,3),(3,19),(19,20),(20,4),(4,21),(19,5),(5,6),(6,7),(19,8),(8,9),(9,10),
      (20,11),(11,12),(12,13),(20,14),(14,15),(15,16)]
if "horses" in FEATURES: ns.COATS.update(vr.COATS_EXT)         # more coat colours (variety.py)
COATS = list(ns.COATS)
CHECK = os.environ.get("CHECK_BBOX") == "1"
CHECK_VIS = os.environ.get("CHECK_VIS") in ("1", "crop")     # marker pass: independent check of every point's visibility flag (CHECK_VIS=crop: only on crop frames)
VIS_ALL = os.environ.get("CHECK_VIS") == "1"
RUGS = [(0.35, 0.03, 0.10), (0.03, 0.08, 0.30), (0.05, 0.25, 0.12), (0.10, 0.10, 0.10)]
KINDS = ["standing", "eating", "sternal", "lateral_l", "lateral_r"]
def font(sz):
    try: return ImageFont.load_default(size=sz)
    except TypeError: return ImageFont.load_default()

def camera_effects(im, night, rng, salt=0, ev=0.0):
    if os.environ.get("NOCTA_CLEAN") == "1": return im, {"clean": True}
    """What a surveillance camera does to the picture, with random strength (not tuned to one camera): colour washed out or tinted, contrast
    curve, lens haze and glare, for IR night frames a bright IR-LED hot spot, glow at the bottom and a vignette, luminance and colour sensor
    noise (stronger when the exposure was raised), softening, sharpening, the camera's own JPEG compression, then the on-screen overlay.
    For the frames of a clip the same rng state is used for every frame (same haze and overlay); salt changes only the noise."""
    a = np.asarray(im).astype(np.float32); flags = {}; yy, xx = np.mgrid[0:ns.H, 0:ns.W]
    if night: a = np.repeat(a.mean(axis=2, keepdims=True), 3, axis=2)
    else:
        g = a.mean(axis=2, keepdims=True); a = g + (a - g) * rng.uniform(0.45, 1.0)                  # washed-out colour
        a = a * np.array([rng.uniform(.94, 1.06), 1.0, rng.uniform(.94, 1.06)], dtype=np.float32)       # white balance error
    c = rng.uniform(-0.05, 0.3); lift = rng.uniform(0, 14); a = lift + (127.5 + (a - 127.5) * (1 + c)) * (1 - lift / 255)   # contrast and black level
    if night:
        ir = rng.uniform(0, 1); flags["ir_glare"] = round(ir, 2)
        cx, cy, sg = rng.uniform(.3, .7) * ns.W, rng.uniform(.35, .85) * ns.H, rng.uniform(.3, .6) * ns.W
        a = a + (255 - a) * (0.4 * ir * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg * sg)))[..., None]       # IR LED hot spot
        r2 = ((xx - ns.W / 2) / (ns.W / 2)) ** 2 + ((yy - ns.H / 2) / (ns.H / 2)) ** 2; a = a * (1 - (rng.uniform(0, 0.45) * r2 / 2))[..., None]
    if rng.random() < (0.85 if night else 0.4):                  # haze + glare blobs, mostly in the lower part
        haze = rng.uniform(0.05, 0.42 if night else 0.25); a = a * (1 - haze) + (150 if night else 170) * haze
        for _ in range(rng.randint(1, 5 if night else 3)):
            cx, cy, sg, amp = rng.uniform(0, ns.W), rng.uniform(ns.H * .6, ns.H * 1.1), rng.uniform(50, 190), rng.uniform(.2, .75)
            g = amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg * sg)); a = a + (255 - a) * g[..., None]
        flags["haze"] = True
    nrng = np.random.default_rng(rng.randint(0, 10**9) + salt); sg_n = rng.uniform(3.5, 11) * (1 + 0.3 * max(0.0, ev)) * (1.25 if night else 1.0)   # a dark scene amplified by the camera is noisier
    lum = nrng.normal(0, sg_n, a.shape[:2])[..., None]; chroma = nrng.normal(0, sg_n * 0.45, a.shape) * (0 if night else 1)
    a = a + lum * rng.uniform(.6, 1.0) + chroma
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
    if rng.random() < 0.5: im = im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(1.0, 2.0), percent=int(rng.uniform(60, 160)), threshold=1)); flags["sharpen"] = True
    if rng.random() < 0.7:                                       # the camera's own JPEG: blocks and ringing before our own compression
        import io; b = io.BytesIO(); im.save(b, "JPEG", quality=rng.randint(35, 75)); b.seek(0); im = Image.open(b).convert("RGB"); flags["cam_jpeg"] = True
    if rng.random() < 0.8:                                      # timestamp, logo, camera id
        d = ImageDraw.Draw(im)
        ts = f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/2026 {rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d} " + rng.choice(["MON","TUE","WED","THU","FRI","SAT","SUN"])
        d.text((ns.W // 2 - 95, 8), ts, fill=(255, 255, 255), font=font(14), stroke_width=1, stroke_fill=(0, 0, 0))
        d.text((14, ns.H - 46), f"stable {rng.randint(1, 9)}", fill=(235, 235, 235), font=font(24))
        d.text((ns.W - 44, ns.H - 20), f"ME{rng.randint(1, 30):02d}", fill=(255, 255, 255), font=font(12), stroke_width=1, stroke_fill=(0, 0, 0))
        flags["overlay"] = True
    return im, flags

SCENE = {}                                                      # what was randomised in the scene being built (goes to the meta file)
cam_ref = [None]; sc_ref = [None]                                                 # the scene being built (populate() needs it)
CAMSPEC = {}                                                    # camera description of the frame being built (goes to the meta file)
def build_scene_preset(rng, idx):
    """Scene from one of the 25 stall presets (stalls.py): footprint, walls, door, ceiling, floor, building, camera by the section 7 rules, light."""
    pid = PL["stall"] if "stall" in PL else idx % sl.N_PRESETS + 1 if STALL_PRESET == "all" else int(STALL_PRESET) if STALL_PRESET else rng.randint(1, sl.N_PRESETS)
    cctv = CCTV or PL.get("profile") == "cctv"
    if cctv:                                                    # CCTV profile: lens "cctv" (barrel) unless the plan asks for the fisheye; mount decided by Stall.cctv_pose
        CAMSPEC.update(vr.camera_spec(rng, "corner", PL.get("lens") or "cctv", PL.get("aspect") or rng.choices(["16:9", "4:3"], [0.75, 0.25])[0]), profile="cctv")
        CAMSPEC.update({k: PL[k] for k in ("cctv_mount", "cctv_wall", "height_range", "fov", "barrel", "ring_az", "ring_jit") if k in PL})
    else: CAMSPEC.update(vr.camera_spec(rng, **{k: PL[k] for k in ("mount", "lens", "aspect") if k in PL}))
    ns.set_resolution(*vr.ASPECTS[CAMSPEC["aspect"]])
    if NATURAL and pid != 26: CAMSPEC.update(lens="wide", fov=round(PL.get("fov") or rng.uniform(62, 70), 1))      # ordinary lens: no wide-angle stretching of the horse
    sc = ns.reset(); sc_ref[0] = sc
    if LIGHTING:
        lname = PL.get("light") or opt.get("--light") or (lt.pick(rng, lt.CCTV_SHARES, lt.CCTV_WEIGHTS) if cctv else lt.pick(rng)); pr_ = lt.PRESETS[lname]
        SCENE["light"] = dict(mode=pr_["mode"], preset=lname, category=pr_["cat"]); night = bool(pr_["ir"])
    else:
        SCENE["light"] = dict(mode=opt.get("--light") or vr.light_mode(rng)); night = SCENE["light"]["mode"] == "night_ir"     # --light forces a mode (for contact sheets)
    if pid == 26:
        import refstall; refstall.OPT.clear(); refstall.OPT.update(PL.get("box") or {})
        if "cam" in PL: CAMSPEC["cam"] = PL["cam"]
    st = sl.build(sc, rng, pid); STALL[0] = st
    if NATURAL: sc.cycles.samples = 72                           # sharper straw, hair and wood
    if not LIGHTING and SCENE["light"]["mode"] == "day_window" and not st.room["window"] and st.room["ceiling"]:    # sun cannot get under a closed roof: diffuse daylight instead
        SCENE["light"].update(mode_requested="day_window", mode="day_diffuse")
    cam = st.camera(sc, rng, CAMSPEC); cam_ref[0] = cam; SCENE["stall"] = st.describe()
    return sc, cam, night, st.size

def build_scene(rng, idx=0):
    """Stall, camera, light. Returns (scene, camera, night, stall size). Also tells coats.py whether this is an IR night frame."""
    import coats; r = _build_scene(rng, idx); coats.IR = bool(r[2]); return r

def _build_scene(rng, idx=0):
    CAMSPEC.clear(); SCENE.clear(); STALL[0] = None
    if "stalls" in FEATURES and (STALL_PRESET or rng.random() < STALL_SHARE): return build_scene_preset(rng, idx)
    if "cams" in FEATURES: CAMSPEC.update(vr.camera_spec(rng)); ns.set_resolution(*vr.ASPECTS[CAMSPEC["aspect"]])
    else: ns.set_resolution(640, 480)
    sc = ns.reset(); sc_ref[0] = sc; night = rng.random() < 0.35
    if "light" in FEATURES: SCENE["light"] = dict(mode=opt.get("--light") or vr.light_mode(rng)); night = SCENE["light"]["mode"] == "night_ir"
    size = rng.uniform(3.2, 4.0)
    kw = {}
    if "tex" in FEATURES: kw["wall_mats"], kw["floor_mat"], tdesc = vr.stall_materials(rng); SCENE.update(tdesc)
    if "interior" in FEATURES: kw["floor_extra"] = 0.12                  # the bedding ends at the walls; the aisle and the neighbours are the building's
    sty = rng.choice(["bars", "bars", "bars", "solid"]); SCENE["stall"] = dict(preset=0, name="legacy", group="legacy", sx=round(size, 2), sy=round(size, 2), style=sty)
    ns.make_stall(sc, size=size, style=sty, rng=rng, **kw)
    if "cams" in FEATURES: cam = vr.build_camera(sc, rng, size, CAMSPEC)
    else:
        cx, cy = rng.uniform(-.5, .5) * size, rng.uniform(-.55, -.2) * size
        cam = ns.make_camera(sc, (cx, cy, rng.uniform(2.6, 3.4)), (rng.uniform(-.3, .3), rng.uniform(0, .5), rng.uniform(.2, .8)),
                             lens_mm=rng.uniform(2.0, 3.0))
    cam_ref[0] = cam
    if "light" in FEATURES: pass                                 # lights are made after the interior is built (add_distractors): they need the window
    elif night:
        ns.set_world(sc, (1, 1, 1), 0.01)
        ld = bpy.data.lights.new("ir", 'POINT'); ld.energy = rng.uniform(250, 500); ld.shadow_soft_size = 0.05
        lo = ns.link(bpy.data.objects.new("ir", ld)); lo.location = cam.location
    else:
        ns.set_world(sc, (0.85, 0.9, 1.0), rng.uniform(0.5, 1.0))
        ld = bpy.data.lights.new("sun", 'SUN'); ld.energy = rng.uniform(1.0, 3.0); ld.angle = 0.3
        lo = ns.link(bpy.data.objects.new("sun", ld)); lo.rotation_euler = (rng.uniform(.3, .9), 0, rng.uniform(0, 6.28))
    return sc, cam, night, size

WALL_MARGIN = 0.2 if "interior" in FEATURES else 0.05          # the horse must stay this far from the walls (door, hay net and the like hang there)
def add_distractors(rng, size, fl, avoid=()):
    """Neighbour horse, person, bucket and feeder: never labelled. With the interior feature the buckets and feeder are replaced
    by the fittings and loose objects of variety.populate() (door, window, drinker, hay net, hay pile, droppings, rug, halter,
    buckets of several shapes); `avoid` = floor discs (x, y, r) the loose objects keep clear of (the horse)."""
    s2 = size / 2
    if STALL[0] is not None:                                    # preset stall: the neighbours stand where the preset built their stalls
        if rng.random() < 0.6 and STALL[0].neigh and (not NATURAL or STALL[0].pid == 26):
            c = rng.choice(STALL[0].neigh)
            ns.make_horse("neighbour", rng.choice(["standing", "eating", "sternal"]), (c[0] + rng.uniform(-.5, .5), c[1] + rng.uniform(-.5, .5)), rng.uniform(0, 6.283),
                          scale=rng.uniform(0.88, 1.05), coat=rng.choice(COATS), rng=rng, model=MODEL, look=(vr.horse_look(rng) if "horses" in FEATURES else None)); fl["neighbour"] = True
        if rng.random() < 0.3 and not NATURAL:
            if rng.random() < 0.5 and (pl := STALL[0].spot(rng, avoid, 0.3, 0.2)): fl["person"] = "inside"
            else: pl = (rng.uniform(-.8, .8) * STALL[0].hx, -STALL[0].hy - rng.uniform(.4, 1.2)); fl["person"] = "outside"
            ns.make_person("person", pl, rng.uniform(0, 6.283), rng=rng); PERSON[0] = pl if fl["person"] == "outside" else None
        SCENE["interior"] = STALL[0].populate(sc_ref[0], rng, avoid); fl["props"] = True
        if LIGHTING:
            d = lt.setup(sc_ref[0], rng, cam_ref[0], STALL[0], SCENE["light"]["preset"], FOCUS[0], person=PERSON[0]); LCTX["ctx"] = d.pop("_ctx"); LCTX["P"] = d.pop("cam")
            if NATURAL: LCTX["P"].update(awb_k=0.35, ae_target=0.45, ae_bias=0.0, ae_jitter=0.03, contrast=0.22, sat=1.05)      # neutral, not bluish, no burnt-out white coat
            LCTX.pop("cctv", None)
            if CAMSPEC.get("profile") == "cctv":                  # CCTV output stage (cctv_degrade): more saturated colour, little ISP smoothing in colour mode
                import cctv_degrade as cd_; LCTX["cctv"] = cd_.camera(LCTX["P"], LCTX["P"]["seed"] + 17)
                if MILD: cd_.mild(LCTX["P"], LCTX["cctv"])            # v0.11m: about half the noise, lighter JPEG, smaller halo, weaker WB error / black lift
            SCENE["light"].update({k: v for k, v in d.items() if k not in ("preset", "category", "mode")}); SCENE["light"]["cam"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in LCTX["P"].items() if k != "bloom"}
        else: SCENE["light"].update(vr.setup_light(sc_ref[0], rng, cam_ref[0], size, STALL[0].room, SCENE["light"]["mode"]))
        return
    if rng.random() < 0.6:                                      # horse in a neighbouring stall
        side = rng.choice([(-1, 0), (1, 0), (0, 1)]); off = size + rng.uniform(-.4, .4)
        ns.make_horse("neighbour", rng.choice(["standing", "eating", "sternal"]),
                      (side[0] * off + rng.uniform(-.5, .5) * (side[0] == 0), side[1] * off + rng.uniform(-.5, .5) * (side[1] == 0)),
                      rng.uniform(0, 6.283), scale=rng.uniform(0.88, 1.05), coat=rng.choice(COATS), rng=rng, model=MODEL, look=(nl := vr.horse_look(rng) if "horses" in FEATURES else None)); fl["neighbour"] = True
    if rng.random() < 0.3:                                      # person inside the stall or just outside
        if rng.random() < 0.5: pl = (rng.uniform(-s2 + .3, s2 - .3), rng.uniform(-s2 + .3, s2 - .3)); fl["person"] = "inside"
        else: pl = (rng.choice([-1, 1]) * (s2 + rng.uniform(.3, .9)), rng.uniform(-s2, s2)); fl["person"] = "outside"
        ns.make_person("person", pl, rng.uniform(0, 6.283), rng=rng)
    if "interior" in FEATURES: SCENE["interior"] = vr.populate(sc_ref[0], rng, size, avoid, ceiling="light" in FEATURES); fl["props"] = True
    elif rng.random() < 0.7: ns.make_props(size, rng=rng); fl["props"] = True
    if "light" in FEATURES:
        SCENE["light"].update(vr.setup_light(sc_ref[0], rng, cam_ref[0], size, SCENE.get("interior", {}).get("room"), SCENE["light"]["mode"]))

def render_checks(sc, horse, K, lab, mk, name, fl, ae=True, vis=None, salt=0):
    """Render the frame; pixel box (always for the rigged horse, whose box comes from pixels) and the optional marker pass."""
    png = f"{out}/_tmp.png"
    if LIGHTING: fl["exposure"] = 0.0
    elif "light" in FEATURES:                                    # auto exposure like the camera (once per clip: ae=False keeps the value)
        fl["exposure"] = round(vr.auto_exposure(sc, mk, f"{out}/_ae.png", lo=-3.5 if STALL[0] is not None else -1.5), 2) if ae else round(sc.view_settings.exposure, 2)
    t_r = time.time()
    if LIGHTING:
        lin = lt.render_linear(sc, f"{out}/_lin.exr")
        if os.environ.get("NOCTA_KEEP_LIN") == "1":              # keep the scene-linear render and the camera parameters: re-develop offline (scripts/tools/degrade_stats.py)
            os.makedirs(f"{out}/lin", exist_ok=True); np.save(f"{out}/lin/{name}_{salt}.npy", lin.astype(np.float16))
            json.dump(dict(P=LCTX["P"], cctv=LCTX.get("cctv")), open(f"{out}/lin/{name}_{salt}.json", "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    else: ns.render(sc, png)
    fl["render_s"] = round(time.time() - t_r, 2)       # time of the main render only
    hairy = ns.INFO[horse].get("model") == "rig"               # mane and tail are hair strands: the box is taken from pixels (spec, section 4)
    if CHECK or hairy:
        pb = ns.pixel_box(sc, horse, f"{out}/alpha_{name}.png" if os.environ.get("NOCTA_KEEP_ALPHA") == "1" else f"{out}/_alpha.png", mask=mk)
        if pb: fl["box_diff_px"] = [round(lab["box"][k] - pb[k], 1) for k in range(4)]   # box from vertices and hair samples minus pixel box
        if pb and hairy: lab["box"] = pb; fl["box_source"] = "pixels"
    if CHECK_VIS if vis is None else vis:                       # per point: [v in the label, marker px seen, marker px unoccluded, share seen, alternatives, point inside zone]
        mp = ns.marker_pass(sc, horse, K, f"{out}/markers/{name}.png", mask=mk)
        inz = lambda x, y: bool(mk[min(int(y), ns.H - 1), min(int(x), ns.W - 1)] > 0)
        fl["vis_check"] = {k: [lab["kp"][j][2], mp[k][0], mp[k][1], round(lab.get("frac", {}).get(k, -1), 3),
                               lab.get("frac_nohair", {}).get(k, -1), inz(lab["kp"][j][0], lab["kp"][j][1])] for j, k in enumerate(ns.KPT)}
    if LIGHTING:
        im, info = lt.develop(lin, LCTX["P"], random.Random(LCTX["P"]["seed"]), salt=salt); fl["sensor"] = info; return im
    return Image.open(png).convert("RGB")

def truth_json(name, lab, mk, crop):
    """truth/<frame>.json: true pixel coordinates of all 22 points (also outside the frame; null if the lens cannot image the point at all),
    the label's v, and why a point is not visible: out_of_frame, zone (painted area), own_body, wall, human, other_horse. Not used for training."""
    pts = []
    for j, n in enumerate(ns.KPT):
        x, y, v = lab["kp"][j]; t = lab["true_xy"].get(n); inf = t is not None and 0 <= t[0] < ns.W and 0 <= t[1] < ns.H
        pts.append(dict(name=n, x=None if t is None else round(t[0], 2), y=None if t is None else round(t[1], 2), v=v, in_frame=bool(inf),
                        in_zone=bool(inf and mk[min(int(t[1]), ns.H - 1), min(int(t[0]), ns.W - 1)] > 0), reason=lab["reasons"].get(n) or "visible"))
    json.dump(dict(image=name, size=[ns.W, ns.H], pose=CUR_POSE or None, box=[round(b, 2) for b in lab["box"]], crop=crop, points=pts), open(f"{out}/truth/{name}.json", "w"), indent=1)

def finish_frame(raw, fl, salt=0, seed_add=0):
    """Camera output stage after develop(): cctv_degrade for the CCTV profile (calibrated by E5), else lighting.finish (0.8)."""
    if "cctv" in LCTX and os.environ.get("NOCTA_CLEAN") != "1":
        import cctv_degrade as cd_; im, info = cd_.apply(raw, LCTX["cctv"], salt=salt); fl["cctv_out"] = dict(info, noise=round(LCTX["cctv"]["noise"], 2), sharpen=LCTX["cctv"]["sharpen"]); return im
    return lt.finish(raw, random.Random(LCTX["P"]["seed"] + seed_add))

def write_frame(name, im, mask, mk, lab, q, title, fl, crop=None):
    """Save raw frame, mask, zone-masked frame, label, overlay and truth json. Returns the meta fields of the frame."""
    truth_json(name, lab, mk, crop)
    if os.environ.get("NOCTA_CLEAN") == "1": q = 98                 # reference frames: near-lossless JPEG
    im.save(f"{out}/raw/train/{name}.jpg", quality=q)
    mask.save(f"{out}/masks/train/{name}.png")
    Image.composite(im, Image.new("RGB", im.size, (114, 114, 114)), mask).save(f"{out}/images/train/{name}.jpg", quality=q)
    open(f"{out}/labels/train/{name}.txt", "w").write(ns.yolo_line(lab) + "\n")
    inside = sum(1 for x, y, v in lab["kp"] if v == 2 and mk[min(int(y), ns.H - 1), min(int(x), ns.W - 1)] > 0)
    S = 2; ov = im.resize((ns.W * S, ns.H * S)); d = ImageDraw.Draw(ov); x1, y1, x2, y2 = lab["box"]
    edge = mask.resize((ns.W * S, ns.H * S)).filter(ImageFilter.FIND_EDGES); ov.paste((255, 0, 255), mask=edge)
    d.rectangle([x1 * S, y1 * S, x2 * S, y2 * S], outline=(0, 255, 0), width=2)
    for a, b in SK:
        if lab["kp"][a][2] and lab["kp"][b][2]:
            d.line([lab["kp"][a][0]*S, lab["kp"][a][1]*S, lab["kp"][b][0]*S, lab["kp"][b][1]*S], fill=(255, 255, 0), width=1)
    for nm, (x, y, v) in zip(ns.KPT, lab["kp"]):
        if v:
            c = (255, 0, 0) if v == 2 else (0, 160, 255)
            d.ellipse([x*S-5, y*S-5, x*S+5, y*S+5], fill=c, outline=(255, 255, 255))
            d.text((x*S+7, y*S-6), nm, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    tag = " ".join(k for k, v in fl.items() if v and k not in ("box_diff_px", "vis_check", "box_source", "exposure", "render_s"))
    d.text((8, 40), f"{name}  {title}  {tag}", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    ov.save(f"{out}/overlay/{name}.jpg", quality=88)
    return dict(visible=sum(1 for k in lab["kp"] if k[2] == 2), occluded=sum(1 for k in lab["kp"] if k[2] == 1), visible_inside_zone=inside)

def zone_mask(cam, size):
    mask = Image.new("L", (ns.W, ns.H), 0); ImageDraw.Draw(mask).polygon(STALL[0].zone_polygon(cam) if STALL[0] is not None else ns.zone_polygon(cam, size), fill=255)
    return mask, np.asarray(mask)

meta = []; i = 0; tries = 0; T0 = time.time(); t_last = [T0]
def over_fits(horse):
    """Head and neck may cross the front wall, but only above its beam; the rest keeps the usual distance to the walls."""
    st_ = STALL[0]; co, ev, _m = ns._eval_mesh(bpy.data.objects[horse]); ev.to_mesh_clear()
    out_ = co[:, 1] < -st_.hy + 0.06
    if out_.any() and co[out_, 2].min() < st_.front_h + 0.1: return False
    return bool(st_.fits(co[~out_, :2], 0.06)) and bool(out_.any())
def stall_fields():
    """Top-level meta fields for grouping by stall template."""
    s = SCENE.get("stall", {}); return dict(stall_preset=s.get("preset", 0), stall_name=s.get("name", "legacy"), stall_group=s.get("group", "legacy"))
def frame_time():
    """Wall time since the previous accepted frame (includes the rejected tries), for the before/after render-time comparison."""
    t = time.time(); dt = round(t - t_last[0], 2); t_last[0] = t; return dt
if "--motion" in opt:                                            # ---------------------------------------------- v0.11m motion series
    exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_motion.py")).read())
elif "--series" in opt:                                            # ---------------------------------------------- test series (stage 3)
    import series as srs
    assert LIGHTING and "stalls" in FEATURES and MODEL == "rig"
    if opt["--series"].endswith(".json"): SER = json.load(open(opt["--series"])); ids = [x["id"] for x in SER]     # v0.10: a series plan (make_series_plan.py)
    else: SER = srs.SERIES; ids = [int(x) for x in opt["--series"].split(",")] if opt["--series"] != "all" else [x["id"] for x in srs.SERIES]
    for sp in [x for x in SER if x["id"] in ids]:
        fpl = srs.frame_plan(sp); nf = len(fpl); ok_series = False
        for tries in range(1, 80):
            rng = RNG("series", sp["id"], tries); crng = RNG("series_crop", sp["id"], tries)
            PL.clear(); PL.update({k: sp[k] for k in ("stall", "light", "coat", "mount", "lens", "aspect", "cctv_mount") if k in sp}); PERSON[0] = None
            sc, cam, night, size = build_scene(rng, 0); s2 = size / 2; fl = {}
            look = vr.horse_look(rng, coat=sp["coat"], **({"pattern": "none"} if sp["coat"] in __import__("coats").NO_PATTERN else {})); SCENE["horse"] = look
            rug = look["rug"]; fl["rug"] = rug is not None
            lying = any(c in ("lie_down", "lying_sternal", "roll", "get_up") for c, _ in fpl); mm = 0.9 if lying else 0.7
            limx, limy = STALL[0].limits(mm); loc = (rng.uniform(-limx, limx) * (0.4 if sp["edge"] else 1), rng.uniform(-limy, limy) * (0.4 if sp["edge"] else 1)); yaw = rng.uniform(0, 6.283)
            horse = ns.build_horse_rig("horse", scale=look["scale"], coat=look["coat"], rug=rug, look=look)
            # v0.10 path: walk segments may run several cycles (fraction > 1); the horse keeps the place and heading it reached, so stand / eat
            # after a walk happen where the walk ended. Walking is steered greedily: each frame takes the first turn (preferred random turn
            # first, then turns of growing size to both sides) that keeps the whole horse inside the stall; no turn fits -> new try.
            def pose_at(f, x_, y_, h_):
                clip, fr = fpl[f]
                if clip == "walk":                                    # unclamped cycles; the place comes from the path, not from _fwd
                    P, ovl = ns.CLIPS["walk"][1](fr); P["_fwd"] = 0.0; Pp, ovp = ns.CLIPS["walk"][1](max(0.0, fr - 0.06)); Pp["_fwd"] = 0.0
                    return ns.pose_horse_rig(horse, P, (x_, y_), h_, overlay=ovl, prev=(Pp, ovp))
                t = fr * ns.CLIPS[clip][0]; P, ovl = ns.clip_pose(horse, clip, t)
                return ns.pose_horse_rig(horse, P, (x_, y_), h_, overlay=ovl, prev=ns.clip_pose(horse, clip, max(0.0, t - 0.1)))
            path = []; px, py, ph = loc[0], loc[1], yaw; wseg = -1; turn = 0.0; prev_fr = 0.0; ok = True
            for f in range(nf):
                clip, fr = fpl[f]; seg = srs.segment_of(sp, f); cand = [(px, py, ph)]
                if clip == "walk":
                    if seg != wseg: wseg = seg; turn = math.radians(rng.choice([-1, 1]) * rng.uniform(*sp.get("turn", (15, 60)))); prev_fr = fr
                    d = (fr - prev_fr) * 40.0 * ns.WALK_STEP[horse] * ns.INFO[horse]["scale"]; prev_fr = fr; cand = []
                    for tr in [turn] + [math.radians(a) * sg for a in (40, 80, 120, 170, 240) for sg in ((1, -1) if turn >= 0 else (-1, 1))]:
                        x_, y_, h_ = px, py, ph
                        for _k in range(4): h_ += tr * d / 4; x_ += d / 4 * math.cos(h_); y_ += d / 4 * math.sin(h_)
                        cand.append((x_, y_, h_, tr))
                for c in cand:
                    pose_at(f, *c[:3])
                    if STALL[0].fits(ns.INFO[horse].get("xy"), WALL_MARGIN + 0.02):
                        px, py, ph = c[:3]
                        if clip == "walk" and len(c) > 3: turn = c[3] if abs(c[3]) <= math.radians(80) else turn * 0.5
                        break
                else: ok = False; break
                path.append((px, py, ph))
            if not ok: continue
            def Kat(f): return pose_at(f, *path[f])
            from mathutils import Vector as _V
            Km = Kat(nf // 2); FOCUS[0] = sum([_V(Km[k]) for k in ("withers", "croup", "l_shoulder", "r_shoulder", "l_stifle", "r_stifle")], _V()) / 6
            add_distractors(rng, size, fl, [(loc[0], loc[1], 1.7)]); bpy.context.view_layer.update()
            edge = None
            if sp["edge"]:
                import crops as cr
                edge = cr.setup_frame_edge(crng, cam, Kat(nf - 1))
                if edge is None: continue
            mask, mk = zone_mask(cam, size); labs = []
            for f in range(nf):
                K = Kat(f); lab = ns.label_horse(sc, cam, horse, K, mask=mk)
                if not ns.valid(lab): ok = False; break
            if not ok: continue
            sid = f"seq_{sp['id']:02d}"; q = rng.randint(70, 85) if "cctv" not in LCTX else 95; frames = []; fx_seed = rng.randint(0, 10**9)
            for f in range(nf):
                clip, fr = fpl[f]; dur, _fn, posture, actions = ns.CLIPS[clip]; K = Kat(f); lab = ns.label_horse(sc, cam, horse, K, mask=mk); name = f"{sid}_f{f:03d}"; ffl = dict(fl)
                raw = render_checks(sc, horse, K, lab, mk, name, ffl, ae=False, vis=CHECK_VIS, salt=f)
                im = finish_frame(raw, ffl, salt=f)
                m = write_frame(name, im, mask, mk, lab, q, f"{sid} {clip} t={f / srs.FPS:.1f}s", ffl)
                meta.append(dict(image=name, series=sid, split=sp.get("split", "train"), frame=f, t=round(f / srs.FPS, 3), clip=clip, clip_phase=round(fr, 3), pose=clip, behaviour=behaviour.of_clip(clip), posture=posture, actions=actions,
                                 night=night, model=MODEL, camera=dict(CAMSPEC), scene=dict(SCENE), size=[ns.W, ns.H], **stall_fields(), crop=edge, plan=dict(PL), **m, **ffl)); frames.append(name)
            json.dump(dict(series=sid, what=sp["what"], fps=srs.FPS, frames=frames, segments=sp["segments"], edge=edge, tries=tries), open(f"{out}/clips/{sid}.json", "w"), indent=1)
            print("SERIES", sid, nf, "frames, tries", tries, flush=True); ok_series = True; break
        if not ok_series: print("SERIES FAILED", sp["id"], flush=True)
    json.dump(meta, open(f"{out}/meta_series_{seed:02d}.json", "w"), indent=1); print("DONE series")
elif CLIP:                                                         # ---------------------------------------------- clips
    if MODEL != "rig": sys.exit("clips need the rigged horse (model 'rig')")
    names = list(ns.CLIPS) if CLIP == "all" else CLIP.split(",")
    for c in names:
        if c not in ns.CLIPS: sys.exit(f"unknown clip {c!r}; known: {', '.join(ns.CLIPS)}")
    nframes = 0
    while i < n and tries < n * 40:
        tries += 1; rng = RNG("clip", tries); clip = names[i % len(names)]
        dur, _fn, posture, actions = ns.CLIPS[clip]; nf = int(round(dur * FPS)) + 1
        sc, cam, night, size = build_scene(rng, i); s2 = size / 2; fl = {}
        lying = posture != "standing"; lim = max(0.1, s2 - (0.9 if lying else 0.7) - 0.3); limx, limy = STALL[0].limits(0.9 if lying else 0.7) if STALL[0] is not None else (lim, lim)
        look = vr.horse_look(rng) if "horses" in FEATURES else None; SCENE["horse"] = look
        rug = look["rug"] if look else rng.choice(RUGS) if rng.random() < 0.3 else None; fl["rug"] = rug is not None
        loc = (rng.uniform(-limx, limx), rng.uniform(-limy, limy)); yaw = rng.uniform(0, 6.283)
        horse = ns.build_horse_rig("horse", scale=look["scale"] if look else rng.uniform(0.88, 1.05), coat=look["coat"] if look else rng.choice(COATS), rug=rug, look=look)
        ok = True                                                # pass 1: the horse must stay inside the walls in every frame
        for f in range(nf):
            P, ovl = ns.clip_pose(horse, clip, f / FPS); ns.pose_horse_rig(horse, P, loc, yaw, overlay=ovl)
            if (not STALL[0].fits(ns.INFO[horse].get("xy"), WALL_MARGIN + 0.02)) if STALL[0] is not None else ns.INFO[horse]["extent"] > s2 - WALL_MARGIN: ok = False; break
        if not ok: continue
        add_distractors(rng, size, fl, [(loc[0], loc[1], 1.7)])
        bpy.context.view_layer.update(); mask, mk = zone_mask(cam, size)
        labs = []                                                # pass 2: every frame must be labelable (spec section 4)
        for f in range(nf):
            P, ovl = ns.clip_pose(horse, clip, f / FPS); K = ns.pose_horse_rig(horse, P, loc, yaw, overlay=ovl, prev=ns.clip_pose(horse, clip, max(0.0, f / FPS - 0.1)))
            if not ns.valid(ns.label_horse(sc, cam, horse, K, mask=mk)): ok = False; break
        if not ok: continue
        cid = f"clip_{seed:02d}_{i:03d}_{clip}"; fx_seed = rng.randint(0, 10**9); q = rng.randint(55, 85) if "cctv" not in LCTX else 95; frames = []
        for f in range(nf):                                      # pass 3: render and write
            P, ovl = ns.clip_pose(horse, clip, f / FPS); K = ns.pose_horse_rig(horse, P, loc, yaw, overlay=ovl, prev=ns.clip_pose(horse, clip, max(0.0, f / FPS - 0.1)))
            lab = ns.label_horse(sc, cam, horse, K, mask=mk); name = f"{cid}_f{f:03d}"; ffl = dict(fl)
            raw = render_checks(sc, horse, K, lab, mk, name, ffl, ae=(f == 0))
            if LIGHTING: im = finish_frame(raw, ffl, salt=f)
            else: im, f2 = camera_effects(raw, night, random.Random(fx_seed), salt=f, ev=ffl.get("exposure", 0.0)); ffl.update(f2)
            m = write_frame(name, im, mask, mk, lab, q, f"{clip} t={f / FPS:.2f}s  {'night' if night else 'day'}", ffl)
            meta.append(dict(image=name, clip=cid, frame=f, t=round(f / FPS, 3), pose=clip, behaviour=behaviour.of_clip(clip), posture=posture, actions=actions,
                             night=night, model=MODEL, camera=dict(CAMSPEC), scene=dict(SCENE), size=[ns.W, ns.H], **stall_fields(), frame_s=frame_time(), **m, **ffl)); frames.append(name)
        json.dump(dict(clip=cid, name=clip, posture=posture, actions=actions, fps=FPS, duration_s=round((nf - 1) / FPS, 3),
                       frames=frames, night=night, rug=fl["rug"], doc=(ns.CLIPS[clip][1].__doc__ or "").strip()),
                  open(f"{out}/clips/{cid}.json", "w"), indent=1, ensure_ascii=False)
        i += 1; nframes += nf; print("CLIP", cid, nf, "frames", flush=True)
    json.dump(meta, open(f"{out}/meta_clips_{seed:02d}.json", "w"), indent=1)
    print("DONE", i, "clips,", nframes, "frames,", tries, "tries", "fps", FPS)
else:                                                            # ---------------------------------------------- stills
    STATS = {k: dict(tries=0, accepted=0, scene=0, setup=0, no_pixels=0, v2_lt3=0, box_lt24=0, not_achieved=0, after_pixel_box=0) for k in cr.CROP_KINDS} if CROPS else {}
    def stinc(st, key):
        if st is not None: st[key] += 1
    ti = 0; last_i = -1; CROP_PATIENCE = 60; BASE_PATIENCE = 250     # a frame that cannot be built (e.g. a neighbour-horse crop in a small stall with a lying horse): drop the crop, then the planned pose
    while i < n and tries < n * (40 if CROPS or NATURAL else 15):
        tries += 1; rng = RNG("still", tries)
        if i != last_i: ti = 0; last_i = i
        ti += 1
        ck = cr.kind_of_frame(i, CROP_SHARE) if CROPS else None; dropped = None
        if ck and ti > CROP_PATIENCE: dropped = ck; ck = None
        st = STATS[ck] if ck else None; stinc(st, "tries")
        crng = RNG("crop", tries)                                # own random stream: the crop code never changes the other frames
        PL.clear(); PL.update(PLAN[i] if PLAN else {}); PERSON[0] = None
        if ti > BASE_PATIENCE: PL.pop("base", None)
        if NATURAL:
            nrng = RNG("natural", i)
            PL.setdefault("mount", nrng.choice(["corner", "corner", "wall"])); PL.setdefault("lens", "wide"); PL.setdefault("aspect", "16:9")
            PL.setdefault("stall", 26); PL.setdefault("view", nrng.choice([20, 50, 70, 90, 90, 110, 140, 160]))
            PL.setdefault("light", nrng.choice(["day_overcast", "day_overcast", "day_aisle_door"] if PL["stall"] == 20 else ["day_overcast"])); PL.setdefault("coat", nrng.choices(list(NAT_COATS), weights=list(NAT_COATS.values()))[0]); PL.setdefault("base", nrng.choices(list(NAT_POSES), weights=list(NAT_POSES.values()))[0])
        sc, cam, night, size = build_scene(rng, i); s2 = size / 2; fl = {}
        if dropped: fl["crop_dropped"] = dropped
        CUR_POSE.clear(); pk = None
        if POSE_MIX:
            pk = pick_pose(RNG("pose", tries), base=PL.get("base"), clip=PL.get("clip"))
            if pk is None: stinc(st, "setup"); continue
            kind = pk["label"]; m = 0.9 if pk["lying"] else 0.7; CUR_POSE.update(src=pk["src"], label=kind, **pk["info"])
        else: kind = KINDS[(i + seed) % len(KINDS)]; m = 0.9 if kind.startswith("lat") else 0.7
        lim = max(0.1, s2 - m - 0.3); limx, limy = STALL[0].limits(m) if STALL[0] is not None else (lim, lim)
        force = {}
        if PL.get("coat"):
            import coats as _c; force["coat"] = PL["coat"]
            if PL["coat"] in _c.NO_PATTERN: force["pattern"] = "none"
            elif PL.get("pattern"): force["pattern"] = PL["pattern"]      # 0.9 plans flatten the pattern shares
        if NATURAL: force.update(pattern=PL.get("pattern") or "none", state="clean", face=PL.get("face") or rng.choice(["none", "none", "star", "star", "strip", "star_strip", "blaze"]))
        if NATURAL:                                               # mostly dark legs: none, or one or two low markings
            import coats as _c; legs_ = {k: "none" for k in _c.LEGS}
            for k in rng.sample(list(_c.LEGS), rng.choice([0, 0, 0, 1, 1, 2])): legs_[k] = rng.choice(["coronet", "pastern", "pastern", "sock"])
            force["legs"] = legs_
        look = vr.horse_look(rng, **force) if "horses" in FEATURES else None; SCENE["horse"] = look
        if NATURAL:
            look["rug"] = None; look["dorsal"] = None; look["state"].update(gloss=rng.uniform(0.32, 0.55), dust=rng.uniform(0.0, 0.12))
            if look.get("mane_style") in ("braided", "roached"): look["mane_style"] = "natural"
        rug = look["rug"] if look else rng.choice(RUGS) if rng.random() < 0.3 else None; fl["rug"] = rug is not None
        hloc = (rng.uniform(-limx, limx), rng.uniform(-limy, limy)); hyaw = rng.uniform(0, 6.283)
        if NATURAL and "view" in PL: hyaw = 0.0
        over = NATURAL and str(PL.get("base", "")).startswith("over_front") and getattr(STALL[0], "front_h", None)
        if over:                                                  # head over the front wall: the body faces the aisle, the chest close to the wall
            hloc = (rng.uniform(-limx, limx), -STALL[0].hy + rng.uniform(0.85, 1.25))
        if pk:
            horse = ns.build_horse_rig("horse", scale=look["scale"] if look else rng.uniform(0.88, 1.05), coat=look["coat"] if look else rng.choice(COATS), rug=rug, look=look)
            ns.INFO[horse]["pose"] = kind; K = pk["apply"](horse, hloc, hyaw)
            if over:
                head0 = math.atan2(K["withers"].y - K["croup"].y, K["withers"].x - K["croup"].x)
                hyaw = -math.pi / 2 - head0 + math.radians(rng.uniform(-28, 28)); K = pk["apply"](horse, hloc, hyaw)
            elif NATURAL and "view" in PL:                        # turn the body (croup -> withers) to the wanted angle against the direction to the camera
                head0 = math.atan2(K["withers"].y - K["croup"].y, K["withers"].x - K["croup"].x)
                hyaw = math.atan2(cam.location.y - hloc[1], cam.location.x - hloc[0]) - head0 + math.radians(PL["view"] + rng.uniform(-12, 12))
                K = pk["apply"](horse, hloc, hyaw)
        else:
            horse, K = ns.make_horse("horse", kind, hloc, hyaw, scale=look["scale"] if look else rng.uniform(0.88, 1.05), coat=look["coat"] if look else rng.choice(COATS), rug=rug, rng=rng, model=MODEL, look=look)
        if (not (over_fits(horse) if over else STALL[0].fits(ns.INFO[horse].get("xy"), WALL_MARGIN + 0.02))) if STALL[0] is not None else ns.INFO[horse]["extent"] > s2 - WALL_MARGIN: stinc(st, "scene"); continue     # horse would stick through a wall: try again
        if NATURAL:                                              # aim at the horse; no part of it much closer to the camera than the rest (or the head swells: "llama")
            from mathutils import Vector as _V
            pts = [_V(K[k]) for k in K]; mid = _V([(min(p[a] for p in pts) + max(p[a] for p in pts)) / 2 for a in range(3)])
            cam.rotation_euler = (mid - cam.location).to_track_quat('-Z', 'Y').to_euler(); bpy.context.view_layer.update()
            dist = [(p - cam.location).length for p in pts]
            if ti < 200 and (min(dist) < 1.9 or max(dist) / min(dist) > 1.9): continue
        if NATURAL and posecheck.bad(K): continue                 # head or neck look broken: another try
        cinfo = None
        if ck in ("frame_edge", "close_camera"):                 # camera cuts first: the light and the loose objects are placed for the final camera
            cinfo = (cr.setup_frame_edge if ck == "frame_edge" else cr.setup_close)(crng, cam, K)
            if cinfo is None: stinc(st, "setup"); continue
        from mathutils import Vector as _V
        FOCUS[0] = sum([_V(K[k]) for k in ("withers", "croup", "l_shoulder", "r_shoulder", "l_stifle", "r_stifle")], _V()) / 6
        cxy = [(K[k].x, K[k].y) for k in K]; mx_, my_ = sum(p[0] for p in cxy) / len(cxy), sum(p[1] for p in cxy) / len(cxy)
        if NATURAL and STALL[0] is not None: STALL[0].hay_at = (K["nose"].x, K["nose"].y) if K["nose"].z < 0.75 else None      # a hay heap under the muzzle of an eating horse
        add_distractors(rng, size, fl, [(x, y, 0.45) for x, y in cxy] + [(mx_, my_, 0.75)])
        bpy.context.view_layer.update()
        if ck in ("wall", "human", "other_horse"):
            inside_stall = (lambda x, y: bool(STALL[0].fits(np.array([[x, y]]), 0.15))) if STALL[0] is not None else (lambda x, y: max(abs(x), abs(y)) <= s2 - 0.15)
            def build_nb():
                lk = vr.horse_look(crng) if "horses" in FEATURES else None
                return ns.build_horse_rig("crop_neighbour", scale=crng.uniform(0.88, 1.05), coat=lk["coat"] if lk else crng.choice(COATS), rug=None, look=lk)
            cinfo = cr.setup_wall(crng, sc, cam, horse, K) if ck == "wall" else cr.setup_human(crng, sc, cam, horse, K, inside_stall) if ck == "human" \
                    else cr.setup_other_horse(crng, sc, cam, horse, K, build_nb)
            if cinfo is None: stinc(st, "setup"); continue
        bpy.context.view_layer.update(); mask, mk = zone_mask(cam, size)
        if ck == "zone_edge":
            r_ = cr.cut_zone(crng, cam, K, mk)
            if r_ is None: stinc(st, "setup"); continue
            mask, mk, cinfo = r_
        lab = ns.label_horse(sc, cam, horse, K, mask=mk)
        if not ns.valid(lab):
            if st is not None:
                if lab is None: st["no_pixels"] += 1
                elif sum(1 for k in lab["kp"] if k[2] == 2) < 3: st["v2_lt3"] += 1
                else: st["box_lt24"] += 1
            continue
        if NATURAL and ti < 200:                                 # the whole horse in the frame and large enough
            x1, y1, x2, y2 = lab["box"]
            inside = all(t is not None and 4 <= t[0] < ns.W - 4 and 4 <= t[1] < ns.H - 4 for t in lab["true_xy"].values())
            if not inside or max(y2 - y1, x2 - x1) < 0.42 * ns.H or sum(1 for k in lab["kp"] if k[2] == 2) < 10: continue
        if ck and sum(r == cr.REASON_OF[ck] for r in lab["reasons"].values()) < 2: st["not_achieved"] += 1; continue      # the intended cause hides no point
        name = f"syn_{seed:02d}_{i:04d}"; beh, lsub = behaviour.of_pose(CUR_POSE)
        if DRY:                                                  # geometry only: label from vertices and hair samples, no render
            truth_json(name, lab, mk, None); open(f"{out}/labels/train/{name}.txt", "w").write(ns.yolo_line(lab) + "\n")
            meta.append(dict(image=name, pose=kind, behaviour=beh, lying_sub=lsub, split=PL.get("split", "train"), night=night, camera=dict(CAMSPEC), scene=dict(SCENE),
                             size=[ns.W, ns.H], **stall_fields(), frame_s=frame_time(), plan=dict(PL) or None, pose_info=dict(CUR_POSE) or None, dry=True,
                             visible=sum(1 for k in lab["kp"] if k[2] == 2), occluded=sum(1 for k in lab["kp"] if k[2] == 1)))
            i += 1; continue
        if os.environ.get("CROP_BLEND") == "1" and ck: bpy.ops.wm.save_as_mainfile(filepath=f"{out}/{name}.blend", copy=True)
        raw = render_checks(sc, horse, K, lab, mk, name, fl, vis=(VIS_ALL or bool(ck)) if CHECK_VIS else False)
        if ck and not ns.valid(lab): st["after_pixel_box"] += 1; continue        # the pixel box (spec section 4) is smaller than the vertex box: the threshold again
        if LIGHTING: im = finish_frame(raw, fl, seed_add=1)
        else: im, f2 = camera_effects(raw, night, rng, ev=fl.get("exposure", 0.0)); fl.update(f2)
        q = rng.randint(55, 85) if "cctv" not in LCTX else 95            # CCTV: the camera's own compression is in finish_frame; storing adds almost nothing
        crop = dict(kind=ck, reason=cr.REASON_OF[ck], **cinfo) if ck else None
        m = write_frame(name, im, mask, mk, lab, q, f"{kind}  {'night' if night else 'day'}" + (f"  CROP {ck}" if ck else ""), fl, crop=crop)
        hid = {}
        for r_ in lab["reasons"].values():
            if r_: hid[r_] = hid.get(r_, 0) + 1
        meta.append(dict(image=name, pose=kind, behaviour=beh, lying_sub=lsub, split=PL.get("split", "train"), night=night, model=MODEL, camera=dict(CAMSPEC), scene=dict(SCENE), size=[ns.W, ns.H], **stall_fields(), frame_s=frame_time(),
                         crop=crop, plan=dict(PL) or None, pose_info=dict(CUR_POSE) or None, not_visible_reasons=hid, **m, **fl))
        if st is not None: st["accepted"] += 1
        i += 1
    json.dump(meta, open(f"{out}/meta_{seed:02d}.json", "w"), indent=1); print("DONE", i, "frames,", tries, "tries", "model", MODEL, f"{(time.time() - T0) / max(i, 1):.1f} s per frame")
    if CROPS:
        json.dump(dict(share=CROP_SHARE, frames=i, crop_frames=sum(v["accepted"] for v in STATS.values()), per_kind=STATS), open(f"{out}/crop_stats.json", "w"), indent=1, ensure_ascii=False)
        print("CROP", {k: v for k, v in STATS.items()})
for t in ("_tmp.png", "_alpha.png", "_ae.png"):
    if os.path.exists(f"{out}/{t}"): os.remove(f"{out}/{t}")
