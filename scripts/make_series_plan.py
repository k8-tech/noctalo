"""Plan of video-like series for the CCTV profile (v0.10): python scripts/make_series_plan.py <out.json> [frames=1000] [seed=1] [--day 0.7] [--val 4]
Every series = one scene, one camera, one horse, 30-40 consecutive frames at 5 fps. Only standing and walking behaviour (stand, walk with
turns, tail swish, head shake, and standing with the head down at the floor = "eat"). Day / night split by series (default 70 / 30 %, night is
mostly IR). Train / val split by whole series (never by frames). Render with:
  .venv/bin/python src/gen.py <out> 1 <seed> --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --series <out.json>"""
import sys, json, random, collections
a = sys.argv[1:]; opt = {}
for k in ("--day", "--val", "--eat"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
out = a[0]; total = int(a[1]) if len(a) > 1 else 1000; seed = int(a[2]) if len(a) > 2 else 1
DAY = float(opt.get("--day", 0.7)); NVAL = int(opt.get("--val", 4)); EAT = float(opt.get("--eat", 0.15))
rng = random.Random(f"series-plan:{seed}")
FPS = 5
DUR = {"stand": 3.0, "walk": 2.8, "tail_swish": 1.25, "head_shake": 85 / 60, "eat": 4.0}       # clip lengths in s (nocta_synth.CLIPS); walk played at 0.6x (slow walk inside a stall, keeps hooves planted)
DAY_LIGHTS = {"day_sun_hard": .22, "day_overcast": .28, "day_aisle_door": .14, "edge_hard_shadow": .05, "twilight_morning": .05,
              "twilight_evening": .04, "art_fluorescent": .11, "art_led": .11}
NIGHT_LIGHTS = {"night_ir_medium": .40, "night_ir_strong": .25, "night_ir_weak": .25, "night_duty_lamp": .10}
COATS = ["bay_light", "bay", "bay_dark", "karak", "black", "brown", "chestnut_light", "chestnut_dark", "grey_light", "grey_dapple", "grey_dark",
         "grey_flea", "dun", "buckskin", "mouse", "flaxen", "isabelline", "cremello", "roan_bay", "roan_red", "roan_black"]
STALLS = [s for s in range(1, 26)]

def seg(clip, n, start=0.0):
    """n frames of a clip at its natural speed (walk may run several cycles; the others stop at the end of the clip)."""
    b = start + n / (FPS * DUR[clip])
    return [clip, round(start, 3), round(b if clip == "walk" else min(b, 1.0), 3), n]

def template(kind, n):
    """Segments summing to n frames."""
    r = lambda lo, hi: rng.randint(lo, hi)
    if kind == "stand_walk_stand":
        s1 = r(5, 10); w = r(10, 16); return [seg("stand", s1), seg("walk", w), seg("stand", n - s1 - w)]
    if kind == "walk_stand_swish":
        w = r(10, 16); t = 6; return [seg("walk", w), seg("stand", n - w - t), seg("tail_swish", t)]
    if kind == "stand_shake_walk":
        s1 = r(6, 10); h = 7; return [seg("stand", s1), seg("head_shake", h), seg("walk", n - s1 - h)]
    if kind == "walk_stand_walk":
        w1 = r(8, 12); s = r(6, 10); return [seg("walk", w1), seg("stand", s), seg("walk", n - w1 - s)]
    if kind == "stand_swish_stand":
        s1 = r(10, 14); t = 6; return [seg("stand", s1), seg("tail_swish", t), seg("stand", n - s1 - t, 0.3)]
    if kind == "eat_stand_walk":
        e = r(10, 16); s = r(5, 8); return [seg("eat", e), seg("stand", s), seg("walk", n - e - s)]
    raise ValueError(kind)

KINDS = {"stand_walk_stand": .24, "walk_stand_swish": .17, "stand_shake_walk": .14, "walk_stand_walk": .18, "stand_swish_stand": .12, "eat_stand_walk": EAT}
plan = []; nfr = 0; i = 0
while nfr < total:
    n = rng.randint(30, 40); n = min(n, max(30, total - nfr)) if total - nfr < 30 else n
    plan.append(dict(n=n)); nfr += n
ns_ = len(plan); nday = round(DAY * ns_)
daynight = ["day"] * nday + ["night"] * (ns_ - nday); rng.shuffle(daynight)
kinds = []
for k, w in KINDS.items(): kinds += [k] * round(w * ns_)
while len(kinds) < ns_: kinds.append(rng.choices(list(KINDS), weights=list(KINDS.values()))[0])
rng.shuffle(kinds); kinds = kinds[:ns_]
# variety: every series gets its own stall template (all 26 before any repeats), coats cycle through all 21 before repeating, lights cycle
# through every preset of their day / night group, camera mounts alternate; place, heading, build and markings are drawn per series by gen.py
def cycle(items, n):
    out = []
    while len(out) < n: block = list(items); rng.shuffle(block); out += block
    return out[:n]
coats = cycle(COATS, ns_); stalls = cycle(list(range(1, 27)), ns_); mounts = cycle(["corner", "wall"], ns_)
lq = {"day": cycle(sorted(DAY_LIGHTS, key=lambda k: -DAY_LIGHTS[k]), nday), "night": cycle(sorted(NIGHT_LIGHTS, key=lambda k: -NIGHT_LIGHTS[k]), ns_ - nday)}
# val: NVAL whole series, day and night in the same proportion
# val series: only series whose stall and coat appear nowhere else, so val is a held-out stall and coat
uniq = [j for j in range(ns_) if stalls.count(stalls[j]) == 1 and coats.count(coats[j]) == 1]
val_ids = set(rng.sample([j for j in uniq if daynight[j] == "day"], max(1, round(NVAL * DAY))) +
              rng.sample([j for j in uniq if daynight[j] == "night"], max(1, NVAL - round(NVAL * DAY))))
out_plan = []
for j, e in enumerate(plan):
    light = lq[daynight[j]].pop(); stall = stalls[j]
    segs = template(kinds[j], e["n"])
    assert sum(s[3] for s in segs) == e["n"] and all(s[3] > 0 for s in segs), (kinds[j], segs)
    out_plan.append(dict(id=100 + j, stall=stall, light=light, coat=coats[j], cctv_mount=mounts[j],
                         lens="fisheye" if rng.random() < 0.06 else "cctv", aspect="16:9" if rng.random() < 0.8 else "4:3",
                         segments=segs, nframes=e["n"], edge=False, turn=(15, 75), daynight=daynight[j], kind=kinds[j],
                         split="val_iid" if j in val_ids else "train", what=f"{daynight[j]}: {kinds[j].replace('_', ' ')}"))
json.dump(out_plan, open(out, "w"), indent=1)
C = collections.Counter
print("series", ns_, "frames", sum(e["nframes"] for e in out_plan), "day/night", C(e["daynight"] for e in out_plan),
      "split", C(e["split"] for e in out_plan), "frames per split", {s: sum(e["nframes"] for e in out_plan if e["split"] == s) for s in ("train", "val_iid")})
print("kinds", C(e["kind"] for e in out_plan)); print("distinct stalls", len(set(e["stall"] for e in out_plan)), "coats", len(set(e["coat"] for e in out_plan)), "mounts", C(e["cctv_mount"] for e in out_plan)); print("repeated (stall, coat):", [k for k, v in C((e["stall"], e["coat"]) for e in out_plan).items() if v > 1]); print("lights", C(e["light"] for e in out_plan)); print("stall 26", sum(e["stall"] == 26 for e in out_plan))
