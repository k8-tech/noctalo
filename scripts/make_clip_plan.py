"""Plan of the v0.12 short motion clips: python scripts/make_clip_plan.py <out.json> [--frames 1000] [--seed 12] [--len 14,16] [--day 0.7] [--pilot N]
Short video-like clips (14-16 frames at 5 fps, about 3 s): the horse walks, then does one of two other things:
  A "walk_feed": walk -> sniff_walk (head down at the bedding, foraging while it moves slowly; behaviour feeding)
  B "walk_turn": walk -> turn_haunch (turns round on its haunches; looks around while it turns; behaviour moving)
Stalls: only the three templates Lex picked (v0.11m2 frames: presets 3, 21, 18). The camera is moved around each box on a ring of 12
azimuth slots (30 degrees apart, +-6 degrees jitter) at one fixed height (2.8-2.9 m, capped under the ceiling), always aimed at the box centre.
Coats: the 21 natural solid coats (no rugs, no pinto / spotted patterns: run with NOCTA_RUG_P=0 NOCTA_PLAIN_COAT=1).
Split by whole clip: val_iid = 6 clips whose (stall, ring slot) and coat appear in no train clip.
Render: NOCTA_RUG_P=0 NOCTA_PLAIN_COAT=1 .venv/bin/python src/gen.py <out> 1 <seed> --features all,stalls --stall-share 1 --lighting 1 --cctv 1 --mild 1 --motion <plan.json>"""
import sys, json, random, collections
a = sys.argv[1:]; opt = {}
for k in ("--frames", "--seed", "--len", "--day", "--pilot"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
out = a[0]; TOTAL = int(opt.get("--frames", 1000)); seed = int(opt.get("--seed", 12)); l0, l1 = map(int, opt.get("--len", "14,16").split(","))
DAY = float(opt.get("--day", 0.7)); PILOT = int(opt.get("--pilot", 0)); FPS = 5.0
rng = random.Random(f"clip-plan:{seed}")
STALLS = [3, 21, 18]; NSLOT = 12; HEIGHT = [2.8, 2.9]
DAY_LIGHTS = ["day_overcast", "day_sun_hard", "day_aisle_door", "art_led", "art_fluorescent", "twilight_morning", "day_overcast", "art_led", "edge_hard_shadow", "twilight_evening"]
NIGHT_LIGHTS = ["night_ir_medium", "night_ir_strong", "night_ir_weak", "night_ir_medium", "night_duty_lamp"]
COATS = ["bay_light", "bay", "bay_dark", "karak", "black", "brown", "chestnut_light", "chestnut_dark", "grey_light", "grey_dapple", "grey_dark",
         "grey_flea", "dun", "buckskin", "mouse", "flaxen", "isabelline", "cremello", "roan_bay", "roan_red", "roan_black"]
VAL_COATS = ["bay_light", "grey_flea", "chestnut_dark", "dun"]
KINDS = {"walk_feed": ("walk", "sniff_walk"), "walk_turn": ("walk", "turn_haunch")}
def cycle(items, n):
    o = []
    while len(o) < n: b = list(items); rng.shuffle(b); o += b
    return o[:n]
def script(kind, nf):
    """Walk first (40-55 % of the clip), then the second activity; durations sum to the planner's horizon (clip + 0.6 s)."""
    dur = nf / FPS + 0.6; w = dur * rng.uniform(0.40, 0.55); k1, k2 = KINDS[kind]
    return [[k1, round(w, 2)], [k2, round(dur - w, 2)]]
lens = []
while sum(lens) < TOTAL: lens.append(rng.randint(l0, l1))
if PILOT: lens = [l1] * PILOT
n = len(lens)
val_slots = {(3, 4), (21, 9), (18, 1), (3, 10), (21, 2), (18, 7)} if not PILOT else set()
items = []
stalls = cycle(STALLS, n); kinds = cycle(list(KINDS), n)
slots_free = {st: cycle([s for s in range(NSLOT) if (st, s) not in val_slots], n) for st in STALLS}
vs = sorted(val_slots); vi = 0
for i in range(n):
    if vi < len(vs) and i % max(1, n // max(1, len(vs))) == 3: st, sl = vs[vi]; vi += 1; split = "val_iid"
    else: st = stalls[i]; sl = slots_free[st].pop(); split = "train"
    items.append([st, sl, split])
nday = round(DAY * n); dn = ["day"] * nday + ["night"] * (n - nday); rng.shuffle(dn)
tr_coats = cycle([c for c in COATS if c not in VAL_COATS], n); va_coats = cycle(VAL_COATS, n)
dl = cycle(DAY_LIGHTS, n); nl = cycle(NIGHT_LIGHTS, n)
plan = []
for i, ((st, sl, split), nf) in enumerate(zip(items, lens)):
    kind = kinds[i]
    plan.append(dict(id=500 + i, stall=st, light=dl.pop() if dn[i] == "day" else nl.pop(), coat=va_coats.pop() if split == "val_iid" else tr_coats.pop(),
                     lens="cctv", aspect="16:9" if rng.random() < 0.8 else "4:3", ring_slot=sl, ring_az=round(sl * 30 + rng.uniform(-6, 6), 1), ring_jit=[4.0, 3.0],
                     height_range=HEIGHT, nframes=nf, fps=FPS, script=script(kind, nf), kind=kind, split=split, daynight=dn[i],
                     what=f"{dn[i]} {kind}, stall {st}, camera slot {sl}"))
json.dump(plan, open(out, "w"), indent=1)
C = collections.Counter; tr = [p for p in plan if p["split"] == "train"]; va = [p for p in plan if p["split"] == "val_iid"]
print("clips", n, "frames", sum(lens), "split", C(p["split"] for p in plan), "frames per split", {s: sum(p["nframes"] for p in plan if p["split"] == s) for s in ("train", "val_iid")})
print("kinds", C(p["kind"] for p in plan), "stalls", C(p["stall"] for p in plan), "day/night", C(p["daynight"] for p in plan),
      "camera slots used", len({(p["stall"], p["ring_slot"]) for p in plan}), "coats", len({p["coat"] for p in plan}))
assert not ({p["coat"] for p in va} & {p["coat"] for p in tr}), "val coat in train"
assert not ({(p["stall"], p["ring_slot"]) for p in va} & {(p["stall"], p["ring_slot"]) for p in tr}), "val camera slot in train"
