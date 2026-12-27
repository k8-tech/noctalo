"""Coat colours, patterns, white markings, hooves, mane and tail of the rigged horse (task 3).

Three parts:
  1. tables (COATS: colour of every coat in sRGB as in photographs of real horses) and PARAMS (all shares in one place),
  2. sample(rng): one random look of a horse (coat, pattern, face / leg markings, mane and tail style),
  3. apply(me, rig, name, look): builds the body, hoof and hair shaders from a look. Everything sits in the REST pose coordinates of the
     mesh (Generated coordinates), so markings and patches stay on the skin in every pose.

Shares (PARAMS) can be changed without touching the code:  NOCTA_COAT_PARAMS='{"coat_shares": {"bay": 30, "grey_light": 1}}'  or
NOCTA_COAT_PARAMS=path/to/params.json  (a dict given there replaces the entries of the same name key by key; shares are relative weights).
Night IR frames: set coats.IR = True before the horse is built; the coat is then drawn with its near-infrared reflectance (nir()).
"""
import os, json, math, random
import bpy
import variety as vr

IR = False        # set by gen.py for night_ir frames: coat, hair and hooves get their NIR albedo (grey) instead of the visible colour

COAT_SAT = float(__import__("os").environ.get("NOCTA_COAT_SAT", "1.0"))   # v0.12: < 1 pulls coat colours towards grey (chestnuts read too orange)
def S(r, g, b):
    """sRGB 0..255 -> linear RGB tuple (what the shader sockets take). NOCTA_COAT_SAT scales the saturation (sRGB, around the luma)."""
    if COAT_SAT != 1.0:
        y = 0.299 * r + 0.587 * g + 0.114 * b; r, g, b = (y + (v - y) * COAT_SAT for v in (r, g, b))
    f = lambda v: ((v / 255 + 0.055) / 1.055) ** 2.4 if v / 255 > 0.04045 else v / 255 / 12.92
    return (f(r), f(g), f(b))

def nir(c):
    """Near-infrared albedo (grey) of a coat with visible colour c (linear RGB). Hair and skin are brighter in NIR than in visible light and
    colours merge, so the range is compressed (black ~0.16, bay ~0.31, chestnut ~0.45, light grey ~0.66) but light and dark coats still differ."""
    L = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    v = 0.08 + 0.78 * max(L, 0.0) ** 0.6
    return (v, v, v)

# ---------------------------------------------------------------- 1. tables
# body: colour of the trunk; points: lower legs, ear tips and muzzle (black points of bay, buckskin ...); hair: mane and tail;
# mealy: tan muzzle, flanks and groin (karak, brown); hoof: horn; extra flags: dapple / flea / roan (share of white hairs) / dorsal (stripe).
COATS = {
    "bay_light":      dict(ru="светло-гнедая",  body=S(158, 96, 54),  points=S(52, 36, 28),  hair=S(44, 32, 26),   hoof=S(60, 50, 42)),
    "bay":            dict(ru="гнедая",         body=S(122, 68, 40),  points=S(34, 25, 21),  hair=S(30, 23, 19),   hoof=S(46, 39, 34)),
    "bay_dark":       dict(ru="тёмно-гнедая",   body=S(80, 46, 31),   points=S(28, 21, 18),  hair=S(26, 20, 17),   hoof=S(40, 34, 30)),
    "karak":          dict(ru="караковая",      body=S(48, 33, 27),   points=S(27, 21, 19),  hair=S(25, 19, 17),   hoof=S(38, 33, 30), mealy=S(142, 102, 68)),
    "black":          dict(ru="вороная",        body=S(42, 38, 37),   points=S(36, 32, 31),  hair=S(31, 28, 27),   hoof=S(34, 31, 29)),
    "brown":          dict(ru="бурая",          body=S(86, 56, 42),   points=S(50, 35, 28),  hair=S(40, 29, 24),   hoof=S(44, 37, 32), mealy=S(120, 84, 60)),
    "chestnut_light": dict(ru="светло-рыжая",   body=S(184, 108, 58), hair=S(196, 124, 72),  hoof=S(100, 78, 58)),
    "chestnut_dark":  dict(ru="тёмно-рыжая",    body=S(114, 55, 31),  hair=S(102, 49, 28),   hoof=S(76, 58, 44)),
    "grey_light":     dict(ru="светло-серая",   body=S(208, 205, 200), points=S(150, 146, 142), hair=S(224, 222, 217), hoof=S(88, 82, 76), skin=S(96, 90, 88)),
    "grey_dapple":    dict(ru="серая в яблоках", body=S(170, 167, 164), points=S(112, 108, 106), hair=S(206, 204, 199), hoof=S(78, 72, 68), skin=S(84, 79, 78), dapple=True),
    "grey_dark":      dict(ru="тёмно-серая",    body=S(110, 108, 108), points=S(60, 58, 58),  hair=S(150, 148, 146), hoof=S(58, 54, 52), skin=S(56, 53, 52)),
    "grey_flea":      dict(ru="серая гречневая", body=S(216, 212, 204), points=S(172, 164, 154), hair=S(226, 223, 216), hoof=S(90, 84, 78), skin=S(110, 102, 98), flea=True),
    "dun":            dict(ru="соловая",        body=S(208, 168, 104), hair=S(232, 200, 146), hoof=S(120, 98, 72)),
    "buckskin":       dict(ru="буланая",        body=S(192, 148, 84),  points=S(40, 32, 28), hair=S(38, 31, 27),   hoof=S(52, 44, 38), dorsal=0.6),
    "mouse":          dict(ru="мышастая",       body=S(124, 112, 102), points=S(42, 36, 33), hair=S(40, 34, 31),   hoof=S(48, 42, 38), dorsal=0.8),
    "flaxen":         dict(ru="игреневая",      body=S(164, 88, 44),   hair=S(240, 230, 202), hoof=S(96, 74, 54)),
    "isabelline":     dict(ru="изабелловая",    body=S(228, 200, 148), hair=S(240, 222, 182), hoof=S(150, 128, 100), skin=S(190, 150, 130)),
    "cremello":       dict(ru="кремелло",       body=S(243, 230, 203), hair=S(247, 241, 228), hoof=S(170, 150, 124), skin=S(206, 156, 144)),
    "roan_bay":       dict(ru="гнедо-чалая",    body=S(122, 68, 40),  points=S(34, 25, 21),  hair=S(30, 23, 19),   hoof=S(46, 39, 34), roan=0.55),
    "roan_red":       dict(ru="рыже-чалая",     body=S(172, 100, 54), hair=S(170, 98, 54),   hoof=S(96, 76, 58), roan=0.55),
    "roan_black":     dict(ru="вороно-чалая",   body=S(42, 38, 37),   points=S(36, 32, 31),  hair=S(31, 28, 27),   hoof=S(34, 31, 29), roan=0.5),
}
NO_PATTERN = {"grey_light", "grey_dapple", "grey_dark", "grey_flea", "mouse", "isabelline", "cremello", "roan_bay", "roan_red", "roan_black"}
PATTERNS_RU = {"tobiano": "пегая тобиано", "overo": "пегая оверо", "sabino": "пегая сабино", "leopard": "чубарая леопардовая", "blanket": "чубарая чепрачная"}
FACE_RU = {"star": "звёздочка", "strip": "проточина", "star_strip": "звёздочка+проточина", "blaze": "лысина", "snip": "пятно на носу", "white_muzzle": "белая морда",
           "blaze_muzzle": "лысина+белая морда", "bald": "белая голова"}
LEG_RU = {"coronet": "венчик", "pastern": "бабка", "half_cannon": "полуплюсна", "sock": "чулок", "high_sock": "высокий чулок"}
LEG_Z = {"coronet": 0.17, "pastern": 0.27, "half_cannon": 0.44, "sock": 0.60, "high_sock": 0.86}   # rig units: white up to this height (hoof 0.10, fetlock 0.22, knee 0.62)
LEGS = ("fl", "fr", "hl", "hr")
WHITE = S(238, 232, 222)

# Every share is a relative weight (normalised when sampling). Defaults follow the real stock: bay, chestnut and grey are the commonest
# coats, rare ones (isabelline, cremello, mouse, roans) are 1-2 %.
PARAMS = dict(
    coat_shares=dict(bay=17, bay_light=6, bay_dark=8, karak=4, black=6, brown=3, chestnut_light=10, chestnut_dark=10,
                     grey_light=8, grey_dapple=4, grey_dark=3, grey_flea=2, dun=3, buckskin=3, mouse=1.5, flaxen=2.5,
                     isabelline=1, cremello=1, roan_bay=1.5, roan_red=1.5, roan_black=1),
    pattern_shares=dict(none=93.5, tobiano=2.0, overo=1.2, sabino=1.2, leopard=1.0, blanket=1.0),   # pinto and "chubaray" together 6.5 %
    face_shares=dict(none=38, star=22, strip=10, star_strip=7, blaze=8, snip=4, white_muzzle=4, blaze_muzzle=2, bald=1),
    white_legs_shares={0: 50, 1: 20, 2: 15, 3: 6, 4: 9},            # how many legs carry a white marking
    leg_height_shares=dict(coronet=20, pastern=28, half_cannon=20, sock=22, high_sock=10),
    hind_leg_bias=1.3,                                              # hind legs are marked more often than front ones
    dorsal_stripe_tone="dark",                                      # "dark" (real: the dun stripe is dark) or "light"; the stripe is on buckskin / mouse (and sometimes dun)
    mane_style_shares=dict(natural=80, braided=8, roached=4, trimmed=8),
    tail_style_shares=dict(natural=86, trimmed=9, thin=5),
    mane_length=(0.8, 1.7), tail_length=(0.7, 1.3), mane_density=(0.55, 1.35), tail_density=(0.55, 1.3),
    state_shares=dict(clean=30, matte=18, dusty=20, sawdust=12, sweaty=8, winter=12),   # coat condition (fur.py): shiny, matte, dust and mud, shavings, sweat, winter coat
    tone_jitter=0.10,                                               # +-10 % brightness of the coat colour between horses of one coat
)

def _load_env():
    v = os.environ.get("NOCTA_COAT_PARAMS")
    if not v: return
    try: d = json.load(open(v)) if os.path.exists(v) else json.loads(v)
    except Exception as e: raise SystemExit("NOCTA_COAT_PARAMS: %s" % e)
    set_params(d)

def set_params(d):
    """Replace shares: dicts are merged key by key (so {"coat_shares": {"bay": 30}} changes only the bay share), anything else is replaced."""
    for k, v in d.items():
        if k not in PARAMS: raise KeyError("unknown coat parameter %r (known: %s)" % (k, ", ".join(PARAMS)))
        if isinstance(PARAMS[k], dict) and isinstance(v, dict): PARAMS[k].update({(int(a) if isinstance(a, str) and a.isdigit() else a): b for a, b in v.items()})
        else: PARAMS[k] = v

def effective_shares(key="coat_shares"):
    d = PARAMS[key]; t = float(sum(d.values())); return {k: 100 * v / t for k, v in d.items()}

def _wc(rng, d, allow=None):
    ks = [k for k in d if allow is None or k in allow]; return rng.choices(ks, weights=[d[k] for k in ks])[0]

# ---------------------------------------------------------------- 2. one random look
def sample(rng, coat=None, pattern=None, face=None, legs=None, state=None):
    """Random coat, pattern, white markings (face, legs), hooves, mane and tail of one horse. Arguments force a value (contact sheets)."""
    P = PARAMS
    pat = pattern if pattern is not None else _wc(rng, P["pattern_shares"])
    pat = None if pat in (None, "none") else pat
    allow = [c for c in P["coat_shares"] if not (pat and c in NO_PATTERN)]
    coat = coat or _wc(rng, P["coat_shares"], allow)
    face = face if face is not None else _wc(rng, P["face_shares"])
    if legs is None:
        n = _wc(rng, P["white_legs_shares"]); legs = {k: "none" for k in LEGS}
        pool = list(LEGS); w = [P["hind_leg_bias"] if k[0] == "h" else 1.0 for k in pool]
        for _ in range(n):
            i = rng.choices(range(len(pool)), weights=w)[0]; k = pool.pop(i); w.pop(i); legs[k] = _wc(rng, P["leg_height_shares"])
        if pat == "tobiano": legs = {k: rng.choice(["sock", "high_sock", "high_sock"]) if rng.random() < 0.85 else legs[k] for k in LEGS}
        elif pat == "sabino": legs = {k: rng.choice(["sock", "high_sock", "high_sock"]) for k in LEGS}
        elif pat == "overo": legs = {k: "none" for k in LEGS}
    if pattern is None and face is not None and pat in ("overo", "sabino") and rng.random() < 0.8:
        face = "bald" if pat == "overo" else rng.choice(["blaze_muzzle", "bald"])
    spec = COATS[coat]
    dorsal = None
    if "dorsal" in spec and rng.random() < spec["dorsal"] or coat == "dun" and rng.random() < 0.4: dorsal = P["dorsal_stripe_tone"]
    ms, ts = _wc(rng, P["mane_style_shares"]), _wc(rng, P["tail_style_shares"])
    mane = rng.uniform(*P["mane_length"]); tail = rng.uniform(*P["tail_length"])
    mane *= {"natural": 1.0, "braided": 0.55, "roached": 0.12, "trimmed": 0.45}[ms]; tail *= {"natural": 1.0, "trimmed": 0.62, "thin": 0.9}[ts]
    md = rng.uniform(*P["mane_density"]) * (0.5 if ms == "roached" else 1.0); td = rng.uniform(*P["tail_density"]) * (0.55 if ts == "thin" else 1.0)
    look = dict(coat=coat, pattern=pat, face=face, legs=legs, dorsal=dorsal, seed=rng.randrange(1 << 30),
                tone=round(1 + rng.uniform(-1, 1) * P["tone_jitter"], 3),
                mane=round(mane, 2), tail=round(tail, 2), mane_style=ms, tail_style=ts, mane_density=round(md, 2), tail_density=round(td, 2),
                hoof_light=[k for k in LEGS if legs[k] != "none"], sheen=round(rng.random(), 2))
    look["state"] = __import__("fur").sample_state(random.Random(look["seed"] ^ 0x51a7), PARAMS["state_shares"], force=state)   # own generator: old frames keep their random stream
    return look

def describe(look):
    """Russian one-liner for sheet labels."""
    c = COATS[look["coat"]]["ru"]; p = PATTERNS_RU.get(look["pattern"]); w = [k for k in LEGS if look["legs"][k] != "none"]
    return c + (", " + p if p else "") + (", " + FACE_RU[look["face"]] if look["face"] not in (None, "none") else "") + (", ног белых: %d" % len(w) if w else "")

# ---------------------------------------------------------------- 3. shaders
class G:
    """Thin helper around variety.py's node functions: masks are value sockets (0..1)."""
    def __init__(s, nt): s.nt = nt
    def m(s, op, a, b=None): return vr.math_(s.nt, op, a, b)
    def add(s, *xs):
        r = xs[0]
        for x in xs[1:]: r = s.m('ADD', r, x)
        return r
    def mul(s, *xs):
        r = xs[0]
        for x in xs[1:]: r = s.m('MULTIPLY', r, x)
        return r
    def mx(s, *xs):
        r = xs[0]
        for x in xs[1:]: r = s.m('MAXIMUM', r, x)
        return r
    def gt(s, v, a, b): return vr.smooth(s.nt, v, a, b)                              # 0 below a, 1 above b (a < b)
    def lt(s, v, a, b): return s.m('SUBTRACT', 1.0, vr.smooth(s.nt, v, a, b))        # 1 below a, 0 above b (a < b)
    def band(s, v, lo, hi, soft=0.03): return s.mul(s.gt(v, lo - soft, lo), s.lt(v, hi, hi + soft))
    def inv(s, m): return s.m('SUBTRACT', 1.0, m)
    def mix(s, f, a, b, blend='MIX'): return vr.mixc(s.nt, f, a, b, blend)
    def noise(s, co, sc, detail=3.0, rough=0.5, dist=0.0): return vr.noise(s.nt, co, sc, detail, rough, dist)
    def scaled(s, v, scale, loc=(0, 0, 0)):
        mp = vr.nd(s.nt, "ShaderNodeMapping"); s.nt.links.new(v, mp.inputs[0])
        mp.inputs["Scale"].default_value = scale; mp.inputs["Location"].default_value = loc; return mp.outputs[0]
    def cells(s, co, scale, frac):
        """Voronoi: (distance to the cell centre, 1 for a random `frac` of the cells)."""
        v = vr.nd(s.nt, "ShaderNodeTexVoronoi", attrs=dict(feature='F1'), Vector=co, Scale=scale, Randomness=1.0)
        sp = vr.nd(s.nt, "ShaderNodeSeparateColor"); s.nt.links.new(v.outputs["Color"], sp.inputs[0])
        return v.outputs["Distance"], s.m('SUBTRACT', 1.0, s.gt(sp.outputs["Red"], frac - 0.01, frac + 0.01))

def _tone(c, k): return tuple(min(1.0, x * k) for x in c)

def _leg_sel(g, x, y, k):
    """1 on leg k (fl, fr, hl, hr) below the belly, from the rest-pose coordinates (the horse faces -Y, +X is its left)."""
    side = 1.0 if k[1] == "l" else -1.0; ax = g.m('MULTIPLY', x, side)
    ends = g.lt(y, -0.30, -0.40) if k[0] == "f" else g.gt(y, 0.30, 0.40)
    return g.mul(g.gt(ax, 0.04, 0.08), ends)

def _regions(g, x, y, z):
    """Position masks shared by the body shader: head, legs, trunk, muzzle, face plane, ears."""
    ax = g.m('ABSOLUTE', x)
    head = g.lt(y, -1.33, -1.43)
    legs = g.lt(z, 0.78, 0.9)
    trunk = g.mul(g.gt(z, 0.8, 0.95), g.inv(head))
    cxyz = g.nt.nodes.new("ShaderNodeCombineXYZ"); [g.nt.links.new(s_, cxyz.inputs[i]) for i, s_ in enumerate((x, y, z))]
    md = g.m('SQRT', g.add(g.m('POWER', g.m('MULTIPLY', ax, 0.8), 2.0), g.m('POWER', g.m('SUBTRACT', y, -1.82), 2.0), g.m('POWER', g.m('SUBTRACT', z, 1.86), 2.0)))
    md = g.add(md, g.m('MULTIPLY', g.m('SUBTRACT', g.noise(cxyz.outputs[0], 14.0, 3.0, 0.55), 0.5), 0.09))        # ragged, soft border
    muzzle = g.mul(g.lt(md, 0.09, 0.21), g.lt(y, -1.62, -1.74))                                          # fades with distance from the nose tip
    dz = g.m('SUBTRACT', g.m('SUBTRACT', z, g.m('MULTIPLY', y, 0.82)), 3.466)         # height above the profile line of the face (centre line: ~0)
    face_on = g.mul(head, g.gt(dz, -0.075, -0.04))
    ears = g.mul(g.gt(z, 2.26, 2.32), g.gt(ax, 0.05, 0.08))
    return dict(ax=ax, head=head, legs=legs, trunk=trunk, muzzle=muzzle, face_on=face_on, ears=ears)

def _face_mask(g, f, x, y, z, R):
    ax, fo = R["ax"], R["face_on"]; yb = g.band
    def star(): d2 = g.add(g.m('POWER', g.m('MULTIPLY', ax, 1 / 0.048), 2.0), g.m('POWER', g.m('MULTIPLY', g.m('ABSOLUTE', g.m('SUBTRACT', y, -1.575)), 1 / 0.05), 2.0)); return g.mul(fo, g.inv(g.gt(d2, 0.7, 1.3)))
    def strip(y0=-1.80, y1=-1.60): return g.mul(fo, g.inv(g.gt(ax, 0.014, 0.026)), yb(y, y0, y1, 0.02))
    def blaze(): return g.mul(fo, g.inv(g.gt(ax, 0.045, 0.06)), yb(y, -1.82, -1.52, 0.02))
    def snip(): return g.mul(g.inv(g.gt(ax, 0.06, 0.085)), g.gt(y, -1.86, -1.80), g.lt(y, -1.76, -1.72), g.gt(z, 1.82, 1.88))
    def muzzle(): return R["muzzle"]
    def bald(): return g.mul(fo, g.inv(g.gt(ax, 0.09, 0.11)), g.lt(y, -1.47, -1.43))
    return {"star": star, "strip": strip, "blaze": blaze, "snip": snip, "white_muzzle": muzzle, "bald": bald,
            "star_strip": lambda: g.mx(star(), strip(-1.80, -1.57)), "blaze_muzzle": lambda: g.mx(blaze(), muzzle())}.get(f, lambda: None)()

def _pattern(g, look, x, y, z, p3, R, wz):
    """Patterns: returns (white patch mask, spot mask or None, spot background)."""
    pat = look["pattern"]; rng = random.Random(look["seed"] ^ 0x5bd1); off = tuple(rng.uniform(0, 40) for _ in range(3))
    body = R["trunk"]; head = R["head"]; legs = R["legs"]
    if pat == "tobiano":
        f = g.add(g.noise(g.scaled(p3, (1.15, 1.15, 1.15), off), 1.0, 2.0, 0.5, 0.35), g.m('MULTIPLY', g.gt(z, 1.35, 1.8), 0.22))
        patch = g.mul(g.gt(f, 0.53 + rng.uniform(-0.03, 0.02), 0.56 + rng.uniform(-0.03, 0.02)), g.inv(g.m('MULTIPLY', head, 0.85)), g.gt(z, 0.7, 0.8))
        return patch, None, None
    if pat == "overo":
        f = g.add(g.noise(g.scaled(p3, (1.6, 0.6, 2.2), off), 1.0, 3.0, 0.5, 0.35), g.m('MULTIPLY', g.lt(z, 1.2, 1.5), 0.2))
        zb = g.mul(g.gt(z, 0.92, 1.05), g.lt(z, 1.60, 1.72))
        return g.mul(g.gt(f, 0.52, 0.56), zb, g.inv(head)), None, None
    if pat == "sabino":
        legs_w = g.lt(g.add(z, wz), 0.95, 1.05)
        belly = g.mul(g.lt(g.add(z, g.m('MULTIPLY', g.noise(p3, 4.0, 3.0), 0.4)), 1.23, 1.32), g.gt(z, 0.9, 1.0), g.inv(head))
        return g.mx(g.mul(legs_w, g.gt(z, 0.0, 0.01)), belly), None, None
    if pat == "leopard":
        d, sel = g.cells(g.scaled(p3, (1, 1, 1), off), 19.0, 0.62)
        spots = g.mul(g.inv(g.gt(d, 0.22, 0.34)), sel)
        gate = g.mul(g.gt(z, 0.85, 1.05), g.inv(g.m('MULTIPLY', head, 0.7)))
        return g.mul(gate, 1.0), g.mul(gate, spots), WHITE
    if pat == "blanket":
        gate = g.mul(g.gt(g.add(y, g.m('MULTIPLY', g.noise(p3, 3.0, 3.0), 0.3)), 0.0, 0.18), g.gt(z, 1.2, 1.32))
        d, sel = g.cells(g.scaled(p3, (1, 1, 1), off), 15.0, 0.5)
        return gate, g.mul(gate, g.inv(g.gt(d, 0.24, 0.36)), sel), None
    return None, None, None

def _ir(g, col):
    L = g.m('ADD', g.m('ADD', g.m('MULTIPLY', _sep(g, col, "Red"), 0.2126), g.m('MULTIPLY', _sep(g, col, "Green"), 0.7152)), g.m('MULTIPLY', _sep(g, col, "Blue"), 0.0722))
    v = g.m('ADD', g.m('MULTIPLY', g.m('POWER', g.m('MAXIMUM', L, 0.0), 0.6), 0.78), 0.08)
    c = vr.nd(g.nt, "ShaderNodeCombineColor"); [g.nt.links.new(v, c.inputs[i]) for i in range(3)]; return c.outputs[0]

def _sep(g, col, ch):
    key = id(col)
    sp = vr.nd(g.nt, "ShaderNodeSeparateColor"); g.nt.links.new(col, sp.inputs[0]); return sp.outputs[ch]

def _body(me, look, spec):
    body = me.material_slots[0].material; nt = body.node_tree; bsdf = nt.nodes.get("Principled BSDF"); g = G(nt)
    old = bsdf.inputs["Base Color"].links[0].from_node                                   # coat * painted detail from nocta_synth._rig_materials
    detail = old.inputs[2].links[0].from_socket if old.inputs[2].is_linked else None
    x, y, z, p3 = vr._rest_coords(nt, me); R = _regions(g, x, y, z); k = look["tone"]
    wob = g.m('MULTIPLY', g.m('SUBTRACT', g.noise(p3, 9.0, 3.0, 0.6, 0.3), 0.5), 0.14); wz = wob
    zz, xx, yy = g.m('ADD', z, wob), g.m('ADD', x, wob), g.m('ADD', y, wob)
    wf = g.m('MULTIPLY', wob, 0.45); xf, yf, zf = g.m('ADD', x, wf), g.m('ADD', y, wf), g.m('ADD', z, wf)   # ragged edge of face markings
    col = vr.rgb(_tone(spec["body"], k))
    if "points" in spec:                                                                   # black / dark points: lower legs, muzzle, ear tips
        pm = g.mx(g.lt(zz, 0.55, 0.78), g.mul(R["muzzle"], 0.85), g.mul(R["ears"], R["head"], 0.8)); col = g.mix(pm, col, vr.rgb(_tone(spec["points"], k)))
    elif "skin" in spec:
        pm = g.mx(g.mul(R["muzzle"], 0.9), g.mul(R["ears"], R["head"], 0.7)); col = g.mix(pm, col, vr.rgb(spec["skin"]))
    if "mealy" in spec:                                                                    # tan muzzle, flanks, groin, armpits
        mm = g.mx(g.mul(R["muzzle"], 0.95), g.mul(g.gt(zz, 0.85, 1.0), g.lt(zz, 1.06, 1.42), g.inv(R["head"]), 0.8)); col = g.mix(mm, col, vr.rgb(spec["mealy"]))
    if look["dorsal"]:                                                                     # dorsal stripe along the topline
        dm = g.mul(g.inv(g.gt(R["ax"], 0.022, 0.04)), g.gt(z, 1.45, 1.55), g.band(y, -0.72, 1.08, 0.05), g.inv(R["head"]))
        dc = _tone(spec.get("points", S(40, 32, 28)), k) if look["dorsal"] == "dark" else _tone(S(236, 224, 196), 1.0)
        col = g.mix(g.m('MULTIPLY', dm, 0.9), col, vr.rgb(dc))
    if spec.get("roan"):                                                                   # white hairs mixed into the trunk (head and legs stay solid)
        rm = g.mul(g.gt(g.noise(p3, 140.0, 1.0, 0.5), 0.38, 0.66), g.gt(zz, 0.9, 1.0), g.inv(g.m('MULTIPLY', R["head"], 0.75)), spec["roan"] * 1.3)
        col = g.mix(g.m('MINIMUM', rm, 0.7), col, vr.rgb(S(214, 206, 198)))
    if spec.get("dapple"):                                                                 # dark rings and light centres, on the trunk
        d = vr.voronoi(nt, g.scaled(p3, (1, 1, 1), (3.1, 7.7, 1.3)), 17.0, "F1", "Distance"); zone = g.mul(R["trunk"], g.gt(z, 1.05, 1.3), g.gt(g.noise(p3, 2.0, 2.0), 0.35, 0.5))   # dapples: barrel, shoulder, croup
        ring = g.mul(g.gt(d, 0.34, 0.46), g.inv(g.gt(d, 0.52, 0.72)), zone)
        col = g.mix(g.m('MULTIPLY', ring, 0.38), col, vr.rgb(S(112, 110, 109)))
        col = g.mix(g.m('MULTIPLY', g.mul(g.inv(g.gt(d, 0.12, 0.3)), zone), 0.3), col, vr.rgb(S(226, 224, 220)))
    if spec.get("flea"):                                                                   # fine rust-brown flecks, denser on some parts
        d, sel = g.cells(p3, 95.0, 0.35); fl = g.mul(g.inv(g.gt(d, 0.14, 0.26)), sel, g.gt(g.noise(p3, 3.5, 2.0), 0.42, 0.58), R["trunk"])
        col = g.mix(g.m('MULTIPLY', fl, 0.9), col, vr.rgb(S(148, 92, 58)))
    patch, spots, bg = _pattern(g, look, x, y, z, p3, R, wz)
    if look["pattern"] == "leopard":                                                       # white body with spots of the base colour
        base = vr.rgb(_tone(spec["body"], k)); col = g.mix(patch, col, vr.rgb(WHITE)); col = g.mix(spots, col, base)
    elif look["pattern"] == "blanket":
        col = g.mix(patch, col, vr.rgb(WHITE)); col = g.mix(spots, col, vr.rgb(_tone(spec["body"], k)))
    elif patch is not None: col = g.mix(patch, col, vr.rgb(WHITE))
    marks = None
    fm = _face_mask(g, look["face"], xf, yf, zf, _regions(g, xf, yf, zf)) if look["face"] not in (None, "none") else None
    if fm is not None: marks = fm
    for kk in LEGS:
        h = look["legs"][kk]
        if h == "none": continue
        m = g.mul(_leg_sel(g, xx, yy, kk), g.lt(zz, LEG_Z[h], LEG_Z[h] + 0.04)); marks = m if marks is None else g.mx(marks, m)
    if marks is not None: col = g.mix(marks, col, vr.rgb(WHITE))
    if detail is not None:                                                                 # painted shading of the model, weaker on light coats
        L = 0.2126 * spec["body"][0] + 0.7152 * spec["body"][1] + 0.0722 * spec["body"][2]; kd = 0.45 if L < 0.25 else 0.35
        col = g.mix(1.0, col, g.mix(kd, vr.rgb((1, 1, 1)), detail), 'MULTIPLY')
    # natural tone: darker topline, lighter underside and groin, soft mottling and hair-to-hair grain (a real coat is never one flat colour)
    top = g.mul(g.gt(g.add(z, g.m('MULTIPLY', wob, 1.5)), 1.55, 1.9), R["trunk"]); under = g.mul(g.lt(zz, 1.02, 1.3), g.gt(z, 0.8, 0.95), g.inv(R["head"]))
    col = g.mix(g.m('MULTIPLY', top, 0.55), col, g.mix(1.0, col, vr.rgb((0.62, 0.58, 0.58)), 'MULTIPLY'))
    col = g.mix(g.m('MULTIPLY', under, 0.5), col, g.mix(1.0, col, vr.rgb((1.35, 1.3, 1.22)), 'MULTIPLY'))
    for sc_, lo, hi in ((3.2, 0.82, 1.18), (14.0, 0.86, 1.13), (260.0, 0.80, 1.20)):
        nn_ = g.gt(g.noise(g.scaled(p3, (1, 1, 1), (sc_, 2.3, 5.1)), sc_, 2.0, 0.55), 0.3, 0.7)
        col = g.mix(1.0, col, g.mix(nn_, vr.rgb((lo, lo, lo)), vr.rgb((hi, hi, hi))), 'MULTIPLY')
    import fur                                                                             # coat shader: maps, anisotropic highlight, sheen, relief, states (fur.py)
    fur.finish_body(nt, bsdf, g, me, look, spec, col, R, p3, x, y, z, ir_fn=_ir if IR else None)

def _hooves(me, name, look, spec):
    """Horn: dark under a dark leg, light (striped) under a white one."""
    for sl in me.material_slots:
        if sl.material and sl.material.name.startswith("horse_hooves"): break
    else: return
    m = sl.material.copy(); sl.material = m; nt = m.node_tree; bsdf = nt.nodes.get("Principled BSDF"); g = G(nt)
    x, y, z, p3 = vr._rest_coords(nt, me)
    dark = _tone(spec["hoof"], look["tone"]); light = S(186, 170, 146)
    stripes = g.noise(g.scaled(p3, (60.0, 60.0, 4.0)), 1.0, 2.0, 0.5, 0.2)
    sel = None
    for kk in look["hoof_light"]:
        s_ = _leg_sel(g, x, y, kk); sel = s_ if sel is None else g.mx(sel, s_)
    col = vr.rgb(dark) if sel is None else g.mix(sel, vr.rgb(dark), vr.rgb(light))
    col = g.mix(0.25, col, g.mix(stripes, vr.rgb((0.5, 0.5, 0.5)), vr.rgb((1.3, 1.3, 1.3))), 'MULTIPLY')
    import fur; fur.finish_hoof(nt, bsdf, g, p3, z, col, look, ir_fn=_ir if IR else None)

def _hair(me, name, look, spec):
    """Mane and tail colour of the coat, strand-to-strand variation, length, density, style (braided / roached / trimmed)."""
    hc = _tone(spec["hair"], look["tone"])
    m = bpy.data.materials.new(name + "_hair"); m.use_nodes = True; nt = m.node_tree; bsdf = nt.nodes.get("Principled BSDF"); g = G(nt)
    hi = vr.nd(nt, "ShaderNodeHairInfo"); var = g.m('ADD', g.m('MULTIPLY', hi.outputs["Random"], 0.3), 0.85)
    col = g.mix(1.0, vr.rgb(hc), var, 'MULTIPLY')
    if IR: col = _ir(g, col)
    nt.links.new(col, bsdf.inputs["Base Color"]); bsdf.inputs["Roughness"].default_value = 0.55
    for sl in me.material_slots:
        if sl.material and (sl.material.name.startswith("horse.hair") or sl.material.name.startswith(name + "_hair")): sl.material = m
    for ps in me.particle_systems:
        s = ps.settings
        if ps.name == "mane": f, d, st = look["mane"], look["mane_density"], look["mane_style"]
        elif ps.name == "horse.tail": f, d, st = look["tail"], look["tail_density"], look["tail_style"]
        else: continue
        s.hair_length *= f; s.count = max(20, int(s.count * d))
        if ps.name == "mane" and st == "braided":                                           # short braided strands: curled, clumped, thick
            s.child_type = 'INTERPOLATED'; s.kink = 'BRAID'; s.kink_amplitude = 0.012; s.kink_frequency = 6.0; s.kink_shape = 0.0
            s.use_clump_curve = False; s.clump_factor = 0.5
        if ps.name == "mane" and st == "roached":
            s.count = max(20, int(s.count * 0.5))

def apply(me, rig, name, look):
    """Colour, markings, hooves and hair of a loaded rigged horse from a look made by sample()."""
    spec = COATS[look["coat"]]
    _body(me, look, spec); _hooves(me, name, look, spec); _hair(me, name, look, spec)
    import fur; fur.eye_materials(me, name, ir=IR)

_load_env()
