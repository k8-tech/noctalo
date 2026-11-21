"""Contact sheets of coats (task 3).   python coat_sheet.py <out_prefix> [seed=1] [what=all]
what: coats  -> <prefix>_coats.jpg   one horse of every coat and every pattern, same pose, camera and light, then 12 random horses
      marks  -> <prefix>_marks.jpg   face and leg markings (close-ups)
      ir     -> <prefix>_ir.jpg      the same coats in night IR, with the mean grey level of the horse (also printed as a table)
      all    -> all three.
"""
import sys, os, random, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import nocta_synth as ns, variety as vr, coats, bpy

TW, TH = 400, 300
FONT = next((f for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc") if os.path.exists(f)), None)
def font(n): return ImageFont.truetype(FONT, n) if FONT else ImageFont.load_default()

def plain(coat, pattern=None, face="none", legs=None, seed=1, **kw):
    """A look with nothing random in it (only the colour / pattern asked for): same build, hair and tone for every horse of a sheet."""
    lk = coats.sample(random.Random(seed), coat=coat, pattern=pattern or "none", face=face, legs=legs or {k: "none" for k in coats.LEGS})
    lk.update(tone=1.0, mane=1.0, tail=1.0, mane_style="natural", tail_style="natural", mane_density=1.0, tail_density=1.0, sheen=0.5, scale=1.0,
              aniso=(1, 1, 1), rug=None, build="light")
    if lk["dorsal"]: lk["dorsal"] = coats.PARAMS["dorsal_stripe_tone"]
    if coat in ("buckskin", "mouse"): lk["dorsal"] = coats.PARAMS["dorsal_stripe_tone"]
    lk.update(kw); return lk

def tile(look, ir=False, view="body", yaw=0.55):
    """Render one horse. Day: sun + sky. IR: lamp at the camera, black floor and world; returns (image, mean grey of the horse in IR)."""
    coats.IR = ir
    sc = ns.reset(); ns.set_resolution(TW, TH); sc.render.resolution_x, sc.render.resolution_y = TW, TH; sc.cycles.samples = 40
    if ir:
        ns.set_world(sc, (0, 0, 0), 0.0); fm = ns.mat("f", (0, 0, 0), 1.0)
    else:
        ns.set_world(sc, (0.9, 0.92, 1.0), 1.0); fm = ns.mat("f", (0.55, 0.47, 0.34), 0.9)
        ld = bpy.data.lights.new("sun", 'SUN'); ld.energy = 2.6; lo = ns.link(bpy.data.objects.new("sun", ld)); lo.rotation_euler = (0.6, 0.3, 1.4)
    ns.box("f", (14, 14, .1), (0, 0, -.05), fm)
    h = ns.build_horse_rig("horse", scale=look["scale"], coat=look["coat"], rug=look["rug"], look=look)
    K = ns.pose_horse_rig(h, ns.pose_dict("standing", random.Random(5)), (0, 0), yaw)
    P = lambda n: np.array(K[n][:]); up = np.array([0, 0, 1.0])
    fwd = P("nose") - (P("l_eye") + P("r_eye")) / 2; fwd[2] = 0; fwd /= np.linalg.norm(fwd)            # horizontal direction the horse looks in
    left = np.cross(up, fwd)
    if view == "head":                                                                                  # in front, a little to the left, above the nose
        tg = P("nose") * 0.5 + (P("l_eye") + P("r_eye")) / 4 + np.array([0, 0, 0.0]); cp = tg + fwd * 0.95 + left * 0.38 + up * 0.5; fov = 34
    elif view in ("legs", "legs_r"):
        tg = (P("l_front_hoof") + P("l_hind_hoof") + P("r_front_hoof") + P("r_hind_hoof")) / 4 + np.array([0, 0, 0.35])
        cp = tg + (left if view == "legs" else -left) * 2.1 + fwd * 0.7 + up * 0.2; fov = 44
    else: tg = np.array([0, 0, 0.95]); cp = np.array([2.3, -2.9, 1.4]); fov = 50
    if ir:
        ld = bpy.data.lights.new("ir", 'POINT'); ld.energy = 700; ld.shadow_soft_size = 0.05; lo = ns.link(bpy.data.objects.new("ir", ld)); lo.location = tuple(cp)
    ns.make_camera(sc, tuple(cp), tuple(tg), model="rectilinear", fov_deg=fov)
    ns.render(sc, "out/_cs.png"); im = Image.open("out/_cs.png").convert("RGB"); coats.IR = False
    if not ir: return im, None
    a = np.asarray(im).astype(float).mean(axis=2); m = a > 6; return im, float(a[m].mean()) if m.sum() > 200 else 0.0

def sheet(path, sections, cols=6):
    """sections: list of (title, [(image, caption), ...]). Each section starts on a new row with a header band."""
    rows = []; Y = 0; H = 34
    for t, tl in sections: Y += H + ((len(tl) + cols - 1) // cols) * TH
    sh = Image.new("RGB", (cols * TW, Y), (24, 24, 24)); d = ImageDraw.Draw(sh); y = 0
    for t, tl in sections:
        d.text((10, y + 6), t, fill=(255, 255, 255), font=font(20)); y += H
        for i, (im, cap) in enumerate(tl):
            x0, y0 = (i % cols) * TW, y + (i // cols) * TH; sh.paste(im, (x0, y0)); d.rectangle((x0, y0, x0 + TW - 1, y0 + 22), fill=(0, 0, 0))
            d.text((x0 + 6, y0 + 2), cap, fill=(255, 255, 255), font=font(14))
        y += ((len(tl) + cols - 1) // cols) * TH
    sh.save(path, quality=90)

PAT_BASE = dict(tobiano="bay", overo="chestnut_light", sabino="bay", leopard="bay", blanket="black")
def coat_items(ir=False):
    items = []
    for c, sp in coats.COATS.items():
        im, v = tile(plain(c), ir); items.append((im, sp["ru"] + (f"   IR {v:.0f}" if ir else ""), c, v))
    for p, b in PAT_BASE.items():
        lk = plain(b, p, face="blaze" if p != "tobiano" else "star", legs=None);
        if p in ("tobiano", "sabino"): lk["legs"] = {k: "high_sock" for k in coats.LEGS}
        if p == "overo": lk["face"] = "bald"
        lk["hoof_light"] = [k for k in coats.LEGS if lk["legs"][k] != "none"]
        im, v = tile(lk, ir); items.append((im, coats.PATTERNS_RU[p] + f" ({coats.COATS[b]['ru']})" + (f"   IR {v:.0f}" if ir else ""), p, v))
    return items

def do_coats(prefix, seed):
    items = coat_items(); sec = [("Масти и рисунки: по одной лошади, одна поза, один свет (мастей %d, рисунков %d)" % (len(coats.COATS), len(PAT_BASE)), [(i[0], i[1]) for i in items])]
    rng = random.Random(seed * 7919); rnd = []
    for i in range(12):
        lk = vr.horse_look(rng); im, _ = tile(lk, yaw=rng.uniform(0.3, 0.9)); rnd.append((im, coats.describe(lk) + (" +попона" if lk["rug"] else "")))
    sec.append(("12 случайных лошадей (все параметры случайны: масть, рисунок, отметины, грива и хвост, телосложение, попона)", rnd))
    sheet(prefix + "_coats.jpg", sec); print("wrote", prefix + "_coats.jpg")

def do_marks(prefix, seed):
    face = [(tile(plain("bay", face=f), view="head")[0], "лицо: " + coats.FACE_RU[f]) for f in coats.FACE_RU]
    face.insert(0, (tile(plain("bay"), view="head")[0], "лицо: без отметин"))
    legs = [(tile(plain("bay", legs={"fl": h, "fr": "none", "hl": h, "hr": "none"}, hoof_light=["fl", "hl"]), view="legs")[0], "левые ноги: " + coats.LEG_RU[h]) for h in coats.LEG_RU]
    legs.append((tile(plain("bay", legs={"fl": "none", "fr": "sock", "hl": "pastern", "hr": "high_sock"}, hoof_light=["fr", "hl", "hr"]), view="legs_r")[0], "правые ноги: чулок, бабка, выс. чулок"))
    gr = [(tile(plain("chestnut_dark", face="blaze", legs={"fl": "none", "fr": "none", "hl": "half_cannon", "hr": "half_cannon"}, hoof_light=["hl", "hr"]))[0], "рыжая: лысина, 2 задних полуплюсны"),
          (tile(plain("black", face="star_strip", legs={k: "none" for k in coats.LEGS}))[0], "вороная: звёздочка+проточина, тёмные копыта"),
          (tile(plain("bay", legs={k: "pastern" for k in coats.LEGS}, hoof_light=list(coats.LEGS)))[0], "4 ноги: бабка"),
          (tile(plain("bay", legs={"fl": "none", "fr": "none", "hl": "none", "hr": "coronet"}, hoof_light=["hr"]))[0], "венчик на одной ноге")]
    h = [("Отметины на голове (крупно)", face), ("Отметины на ногах (копыта светлые под белой ногой)", legs + gr)]
    sheet(prefix + "_marks.jpg", h, cols=5); print("wrote", prefix + "_marks.jpg")

def do_ir(prefix, seed):
    items = coat_items(ir=True)
    sheet(prefix + "_ir.jpg", [("Ночной ИК: средний серый (0-255) по лошади; свет и поза те же", [(i[0], i[1]) for i in items])])
    print("%-16s %6s" % ("coat", "IR grey")); [print("%-16s %6.1f" % (i[2], i[3])) for i in items]; print("wrote", prefix + "_ir.jpg")
    return items

if __name__ == "__main__":
    prefix = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1; what = sys.argv[3] if len(sys.argv) > 3 else "all"
    if what in ("coats", "all"): do_coats(prefix, seed)
    if what in ("marks", "all"): do_marks(prefix, seed)
    if what in ("ir", "all"): do_ir(prefix, seed)
