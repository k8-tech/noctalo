"""Contact sheet of the light presets (task 5): the SAME scene and the SAME horse pose, every preset twice (two draws of the preset's light
parameters and two draws of the camera: sun angle / lamp power / IR strength, sensor noise, exposure jitter and so on).

  python light_sheet.py <out_prefix> [--stall 19] [--seed 3] [--presets a,b,c | --cat day,night] [--samples 48] [--cols 4]
                        [--lens wide|fisheye] [--mount corner|center|wall] [--shares day=.35,twilight=.15,artificial=.2,night=.3]
Writes <out_prefix>_sheet.jpg (the sheet), <out_prefix>_frames/<preset>_a.jpg, _b.jpg (frames at full size) and <out_prefix>_meta.json
(light description and camera readout of every frame: gain, shutter, white balance gains, noise level). --shares only changes the share
table printed on the sheet (the presets themselves do not depend on it)."""
import sys, os, random, json, time, math; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import numpy as np
import nocta_synth as ns, variety as vr, stalls as sl, coats, lighting as lt, bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

argv = sys.argv[1:]; opt = {}
for k in ("--stall", "--seed", "--presets", "--cat", "--samples", "--cols", "--lens", "--mount", "--shares", "--cell", "--frames"):
    if k in argv: j = argv.index(k); opt[k] = argv[j + 1]; del argv[j:j + 2]
pre = argv[0]; STALL = int(opt.get("--stall", 19)); SEED = int(opt.get("--seed", 3)); SAMPLES = int(opt.get("--samples", 48)); COLS = int(opt.get("--cols", 4))
NF = int(opt.get("--frames", 2)); CELLW = int(opt.get("--cell", 400)); SHARES = lt.parse_shares(opt.get("--shares"))
names = opt["--presets"].split(",") if "--presets" in opt else [n for c in (opt["--cat"].split(",") if "--cat" in opt else lt.categories()) for n in lt.names(c)]
os.makedirs(f"{pre}_frames", exist_ok=True)
ns.COATS.update(vr.COATS_EXT)

def build(ir):
    """The scene, always built from the same rng seed: stall, camera, props, the horse (standing) and a person in the aisle. Returns the pieces lighting needs."""
    rng = random.Random(SEED); spec = vr.camera_spec(rng, mount=opt.get("--mount", "corner"), lens=opt.get("--lens", "wide"), aspect="4:3"); ns.set_resolution(*vr.ASPECTS[spec["aspect"]])
    sc = ns.reset(); sc.cycles.samples = SAMPLES; coats.IR = ir
    st = sl.build(sc, rng, STALL); cam = st.camera(sc, rng, spec)
    look = vr.horse_look(rng, coat="bay", pattern="none"); m = 0.7; limx, limy = st.limits(m)
    for _ in range(30):                                                           # the horse must fit the stall; the draw is the same every time
        loc = (rng.uniform(-limx, limx) * .5, rng.uniform(-limy, limy) * .5); yaw = rng.uniform(0, 6.283)
        horse, K = ns.make_horse("horse", "standing", loc, yaw, scale=look["scale"], coat=look["coat"], rug=None, rng=rng, model="rig", look=dict(look, rug=None))
        if st.fits(ns.INFO[horse].get("xy"), 0.22): break
        for o in [o for o in bpy.data.objects if o.name.startswith("horse")]: bpy.data.objects.remove(o, do_unlink=True)
    pts = [Vector(K[k]) for k in ("withers", "croup", "l_shoulder", "r_shoulder", "l_stifle", "r_stifle")]; focus = sum(pts, Vector()) / len(pts)
    cxy = [(K[k].x, K[k].y) for k in K]; st.populate(sc, rng, [(x, y, .45) for x, y in cxy])
    person = (st.hx * .55, -st.hy - 1.2); ns.make_person("person", person, math.pi / 2, rng=rng)
    bpy.context.view_layer.update()
    return sc, st, cam, focus, person, spec

def font(sz):
    try: return ImageFont.load_default(size=sz)
    except TypeError: return ImageFont.load_default()

meta = []; frames = {}; T0 = time.time(); probs = lt.preset_probs(SHARES); spec = None
for pi, name in enumerate(names):
    p = lt.PRESETS[name]; t0 = time.time()
    sc, st, cam, focus, person, spec = build(p["ir"])
    for f in range(NF):
        rng = random.Random(SEED * 1000 + pi * 10 + f + 1); c = None
        d = lt.setup(sc, rng, cam, st, name, focus, person=person); c = d.pop("_ctx"); P = d.pop("cam")
        if os.environ.get('LIGHT_DEBUG'): print('   lights:', [(o.name, o.data.type, round(o.data.energy, 4)) for o in bpy.data.objects if o.type == 'LIGHT'], 'world', sc.world.node_tree.nodes['Background'].inputs[1].default_value)
        t1 = time.time(); lin = lt.render_linear(sc, f"{pre}_frames/_lin.exr"); t_r = time.time() - t1
        im, info = lt.develop(lin, P, rng, salt=f); im = lt.finish(im, random.Random(P["seed"]), overlay=False)
        tag = "ab"[f] if f < 2 else str(f); im.save(f"{pre}_frames/{name}_{tag}.jpg", quality=92); frames[(name, f)] = (im, info)
        meta.append(dict(preset=name, frame=tag, render_s=round(t_r, 1), camera=info, light={k: v for k, v in d.items()}, cam_params={k: (round(v, 3) if isinstance(v, float) else v) for k, v in P.items() if k != "bloom"}))
        print(f"{name:22s} {tag}  {info['mode']:5s} gain {info['gain_db']:5.1f} dB  shutter 1/{1 / max(info['shutter_s'], 1e-9):.0f}  noise {info['noise_sd_dn']:4.1f} DN  clip {info['clipped_pct']:5.2f}%  render {t_r:4.1f}s", flush=True)
        lt.clear_lights(c)
    print(f"  [{pi + 1}/{len(names)}] {name} done in {time.time() - t0:.0f}s", flush=True)

# ---- the sheet: presets in rows of COLS/NF presets, two frames side by side per preset, caption under each pair
per_row = max(1, COLS // NF); cw = CELLW; ch = int(cw * ns.H / ns.W); CAP = 38; PAD = 4; HEAD = 150
rows = (len(names) + per_row - 1) // per_row; Wd = per_row * NF * (cw + PAD) + PAD; Ht = HEAD + rows * (ch + CAP + PAD) + PAD
sh = Image.new("RGB", (Wd, Ht), (22, 22, 24)); dr = ImageDraw.Draw(sh); F1, F2, F3 = font(15), font(12), font(20)
CATCOL = dict(day=(255, 214, 102), twilight=(255, 150, 110), artificial=(150, 220, 160), night=(130, 170, 255))
dr.text((PAD + 6, 8), f"Task 5: light presets, one scene and one pose (stall preset {STALL} '{sl.PRESETS[STALL]['name']}', seed {SEED}, camera {spec['mount']}/{spec['lens']}), 2 frames per preset", fill=(240, 240, 240), font=F3)
x = PAD + 6
for c, v in SHARES.items():
    dr.text((x, 40), f"{c} {v * 100:.0f}%", fill=CATCOL[c], font=F1); x += 150
dr.text((PAD + 6, 64), "share of a preset = category share x weight inside the category (the parameters lighting.SHARES and lighting.WEIGHTS); EDGE = extreme case. Every frame = sensor model: auto exposure, white balance, noise from gain.", fill=(170, 170, 175), font=F2)
y0 = 86
for c in lt.categories():
    ps = [n for n in names if lt.PRESETS[n]["cat"] == c]
    if ps: dr.text((PAD + 6, y0), f"{c}: " + ", ".join(f"{n} {probs[n] * 100:.1f}%" for n in ps), fill=CATCOL[c], font=F2); y0 += 15
for i, name in enumerate(names):
    r, k = divmod(i, per_row); x = PAD + k * NF * (cw + PAD); y = HEAD + r * (ch + CAP + PAD)
    for f in range(NF):
        im, info = frames[(name, f)]; t = im.copy(); t.thumbnail((cw, ch)); sh.paste(t, (x + f * (cw + PAD), y))
    cat = lt.PRESETS[name]["cat"]; col = CATCOL[cat]
    dr.text((x + 3, y + ch + 2), f"{name}   [{cat}, {probs[name] * 100:.1f}% of dataset]", fill=col, font=F1)
    a, b = frames[(name, 0)][1], frames[(name, 1)][1] if NF > 1 else frames[(name, 0)][1]
    dr.text((x + 3, y + ch + 20), f"a: {a['mode']} {a['gain_db']:.0f}dB 1/{1 / max(a['shutter_s'], 1e-9):.0f}s noise {a['noise_sd_dn']:.0f}   b: {b['gain_db']:.0f}dB 1/{1 / max(b['shutter_s'], 1e-9):.0f}s noise {b['noise_sd_dn']:.0f}", fill=(190, 190, 195), font=F2)
sh.save(f"{pre}_sheet.jpg", quality=90); json.dump(dict(stall=STALL, seed=SEED, shares=SHARES, probs=probs, frames=meta), open(f"{pre}_meta.json", "w"), indent=1, default=str)
print(f"DONE {len(names)} presets x {NF} frames in {time.time() - T0:.0f}s -> {pre}_sheet.jpg")
