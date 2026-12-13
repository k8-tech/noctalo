"""Plan of the v0.11m motion series: python scripts/make_motion_plan.py <out.json> [--series 33] [--seed 11] [--frames 30,38] [--day 0.7] [--pilot]
Three stall templates only (the stalls of v0.10s series seq_110, seq_114, seq_116: presets 3, 21, 18). Per stall the camera moves around the box
on a ring of 10 azimuth slots (36 degrees apart, +-8 degrees jitter): a mount on the wall line in that direction, 2.4-3.5 m high, looking at the
box centre (stalls.Stall.ring_pose). One camera position, one horse, one coat, one light per series. All 21 coats and day / night IR presets
across the series. Split by whole series: val_iid = 4 series whose ring slot (camera position) and coat appear in no train series.
--pilot: one 30-frame series per stall (train), for the overlay check before the full render.
Render: .venv/bin/python src/gen.py <out> 1 <seed> --features all,stalls --stall-share 1 --lighting 1 --cctv 1 --mild 1 --motion <plan.json>"""
import sys, json, random, collections
a = sys.argv[1:]; opt = {}
for k in ("--series", "--seed", "--frames", "--day"):
    if k in a: j = a.index(k); opt[k] = a[j + 1]; del a[j:j + 2]
PILOT = "--pilot" in a; a = [x for x in a if x != "--pilot"]
out = a[0]; NS = int(opt.get("--series", 33)); seed = int(opt.get("--seed", 11)); f0, f1 = map(int, opt.get("--frames", "30,38").split(",")); DAY = float(opt.get("--day", 0.7))
rng = random.Random(f"motion-plan:{seed}")
STALLS = {3: "seq_110", 21: "seq_114", 18: "seq_116"}
NSLOT = 10
DAY_LIGHTS = ["day_overcast", "day_sun_hard", "day_aisle_door", "art_led", "art_fluorescent", "twilight_morning", "day_overcast", "art_led", "edge_hard_shadow", "twilight_evening"]
NIGHT_LIGHTS = ["night_ir_medium", "night_ir_strong", "night_ir_weak", "night_ir_medium", "night_duty_lamp"]
COATS = ["bay_light", "bay", "bay_dark", "karak", "black", "brown", "chestnut_light", "chestnut_dark", "grey_light", "grey_dapple", "grey_dark",
         "grey_flea", "dun", "buckskin", "mouse", "flaxen", "isabelline", "cremello", "roan_bay", "roan_red", "roan_black"]
VAL_COATS = ["chestnut_light", "grey_dapple", "roan_black", "buckskin"]                  # coats of the 4 val series, used nowhere in train
VAL_SLOTS = {3: [3], 21: [7], 18: [1, 6]}                                                 # ring slots of the val series, used nowhere in train
def cycle(items, n):
    o = []
    while len(o) < n: b = list(items); rng.shuffle(b); o += b
    return o[:n]
plan = []
if PILOT:
    for k, (st, src) in enumerate(STALLS.items()):
        plan.append(dict(id=900 + k, stall=st, stall_src=src, light=["day_overcast", "night_ir_medium", "art_led"][k], coat=["bay", "grey_light", "chestnut_dark"][k],
                         lens="cctv", aspect="16:9", ring_slot=k * 3, ring_az=round(k * 3 * 36 + rng.uniform(-8, 8), 1), ring_jit=[4.0, 3.0], height_range=[2.4, 3.5],
                         nframes=30, fps=5.0, split="train", daynight="night" if k == 1 else "day", what="pilot"))
else:
    per = {st: NS // 3 + (1 if i < NS % 3 else 0) for i, st in enumerate(STALLS)}
    val_spec = [(3, 3), (21, 7), (18, 1), (18, 6)]
    tr_coats = cycle([c for c in COATS if c not in VAL_COATS], NS - len(val_spec)); vcoats = list(VAL_COATS); rng.shuffle(vcoats)
    items = []
    for st, n in per.items():
        nval = sum(1 for s, _ in val_spec if s == st); free = [s for s in range(NSLOT) if s not in VAL_SLOTS[st]]
        slots = cycle(free, n - nval)
        items += [(st, s, "train") for s in slots] + [(st, s, "val_iid") for s2, s in val_spec if s2 == st]
    nday = round(DAY * len(items)); dn = ["day"] * nday + ["night"] * (len(items) - nday); rng.shuffle(dn)
    vd = [i for i, it in enumerate(items) if it[2] == "val_iid"]                           # val: 3 day + 1 night
    for j, i in enumerate(vd):
        want = "night" if j == 1 else "day"
        if dn[i] != want:
            k = next(k for k in range(len(items)) if items[k][2] == "train" and dn[k] == want); dn[i], dn[k] = dn[k], dn[i]
    dl = cycle(DAY_LIGHTS, len(items)); nl = cycle(NIGHT_LIGHTS, len(items))
    for i, (st, slot, split) in enumerate(items):
        coat = vcoats.pop() if split == "val_iid" else tr_coats.pop()
        light = dl.pop() if dn[i] == "day" else nl.pop()
        plan.append(dict(id=200 + i, stall=st, stall_src=STALLS[st], light=light, coat=coat, lens="cctv", aspect="16:9" if rng.random() < 0.8 else "4:3",
                         ring_slot=slot, ring_az=round(slot * 36 + rng.uniform(-8, 8), 1), ring_jit=[4.0, 3.0], height_range=[2.4, 3.5],
                         nframes=rng.randint(f0, f1), fps=5.0, split=split, daynight=dn[i], what=f"{dn[i]} motion, stall {st}, ring slot {slot}"))
json.dump(plan, open(out, "w"), indent=1)
C = collections.Counter
print("series", len(plan), "frames", sum(p["nframes"] for p in plan), "split", C(p["split"] for p in plan),
      "frames per split", {s: sum(p["nframes"] for p in plan if p["split"] == s) for s in ("train", "val_iid")})
print("stalls", C(p["stall"] for p in plan), "day/night", C(p["daynight"] for p in plan), "coats", len(set(p["coat"] for p in plan)))
print("val", [(p["id"], p["stall"], p["ring_slot"], p["coat"], p["light"]) for p in plan if p["split"] == "val_iid"])
tr = [p for p in plan if p["split"] == "train"]; va = [p for p in plan if p["split"] == "val_iid"]
assert not ({p["coat"] for p in va} & {p["coat"] for p in tr}), "val coat in train"
assert not ({(p["stall"], p["ring_slot"]) for p in va} & {(p["stall"], p["ring_slot"]) for p in tr}), "val camera slot in train"
