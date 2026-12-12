"""Balanced plan: python make_plan.py <out_dir> [n=1000] [seed=1] [--profile v1|cctv] [--chunk 100] [--val-iid 0.05] [--val-ood 0.10] [--clip-share 0.25] [--ref-share 0.30]
Writes plan_01.json ... (chunks) and plan_all.json, plus plan_summary.json.

--profile v1 (default, unchanged 0.8 behaviour): every stall template n/25 times, every base pose >= 15, every coat >= 10, light presets by
  category share x weight (all >= 10), mount/lens/aspect balanced.
--profile cctv (0.9): the target camera is ordinary stable CCTV (research/00_SUMMARY.md, section 5):
  camera   lens "cctv" (barrel distortion) 92 %, fisheye circle 8 %; aspect 16:9 75 % / 4:3 25 %; mount and height drawn by Stall.cctv_pose
           (corner or above a wall, 2.5-3.5 m, not aimed at the horse)
  light    lighting.CCTV_SHARES / CCTV_WEIGHTS: IR night ~42 % of the frames
  coats    flattened (near-uniform) coat shares, patterns 60 % none / 8 % each of the five patterns (project decision: maximise coat diversity)
  poses    quotas per behaviour class (behaviour.py): feeding 25, resting 22, lying 20 (sternal 14 / lateral 6), moving 10, unstable 15, other 8 %;
           a share of the frames (--clip-share) is a snapshot of an action clip of the same class instead of a poses2 base pose
  splits   held-out synthetic validation: stall templates HO_STALLS, light presets HO_LIGHTS and coats HO_COATS appear ONLY in split "val_ood"
           (every val_ood frame has at least one held-out factor, half of them all three); "val_iid" frames come from the training distribution."""
import sys, os, json, random, re, ast, collections
args = sys.argv[1:]; opt = {}
for k in ("--profile", "--chunk", "--val-iid", "--val-ood", "--clip-share", "--ref-share"):
    if k in args: j = args.index(k); opt[k] = args[j + 1]; del args[j:j + 2]
out = args[0]; n = int(args[1]) if len(args) > 1 else 1000; seed = int(args[2]) if len(args) > 2 else 1
PROFILE = opt.get("--profile", "v1"); CHUNK = int(opt.get("--chunk", 100))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["NOCTA_NO_BPY"] = "1"
from poses2 import base_poses as bp, sampler as p2s
import behaviour as bh
HERE = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(seed)
def quota(weights, total, minimum=0):
    k = list(weights); q = {a: minimum for a in k}; rest = total - minimum * len(k); tw = sum(weights.values())
    raw = {a: rest * weights[a] / tw for a in k}
    for a in k: q[a] += int(raw[a])
    for a in sorted(k, key=lambda a: raw[a] - int(raw[a]), reverse=True)[: total - sum(q.values())]: q[a] += 1
    return q
def expand(q): l = [a for a, c in q.items() for _ in range(c)]; rng.shuffle(l); return l
# light tables (parsed from lighting.py without importing bpy)
src = open(os.path.join(HERE, "lighting.py")).read()
cat = {m.group(1): m.group(2) for m in re.finditer(r'@preset\("(\w+)", "(\w+)"', src)}
def light_probs(SH, WT):
    pw = {}
    for c in SH:
        names = [x for x in cat if cat[x] == c]; tw = sum(WT[x] for x in names)
        for x in names: pw[x] = SH[c] * WT[x] / tw
    return pw
SH = ast.literal_eval(re.search(r"^SHARES = (\{.*?\})", src, re.M).group(1)); WT = ast.literal_eval(re.search(r"^WEIGHTS = (\{.*?\n\})", src, re.M | re.S).group(1))
csrc = open(os.path.join(HERE, "coats.py")).read()
m_ = re.search(r"coat_shares=dict\((.*?)\)", csrc, re.S); CS = eval("dict(" + m_.group(1) + ")")
NO_PATTERN = ast.literal_eval(re.search(r"^NO_PATTERN = (\{.*?\})", csrc, re.M).group(1))

if PROFILE == "v1":
    stalls = [i % 25 + 1 for i in range(n)]; rng.shuffle(stalls)
    lights = expand(quota(light_probs(SH, WT), n, 10))
    coats = expand(quota(CS, n, 10))
    DIST = p2s.DIST; groups = {g: p2s.GROUP_POSES[g] for g in DIST}; q = {b: 15 for g in groups.values() for b in g}; rest = n - sum(q.values())
    gc = {g: 15 * len(b) for g, b in groups.items()}
    for _ in range(rest):                                       # give each extra frame to the group furthest below its target share, then to its least used base
        g = max(DIST, key=lambda g: DIST[g] * n - gc[g]); b = min(groups[g], key=lambda b: q[b]); q[b] += 1; gc[g] += 1
    bases = expand(q)
    mounts = [["center", "corner", "wall"][i % 3] for i in range(n)]; rng.shuffle(mounts)
    lenses = [["fisheye", "wide"][i % 2] for i in range(n)]; rng.shuffle(lenses)
    aspects = [["4:3", "16:9"][i % 2] for i in range(n)]; rng.shuffle(aspects)
    plan = [dict(stall=stalls[i], light=lights[i], coat=coats[i], base=bases[i], mount=mounts[i], lens=lenses[i], aspect=aspects[i]) for i in range(n)]
    print("groups", collections.Counter(p2s.bp.POSES[b['base']][1].group for b in plan))
else:
    assert PROFILE == "cctv", PROFILE
    HO_STALLS = [4, 9, 13, 18, 23]                                      # one of every five templates (different footprints / wall kinds)
    HO_LIGHTS = ["day_aisle_door", "art_mixed_day_lamp", "twilight_dusk_blue"]          # no IR preset held out: IR must stay ~42 % of train
    HO_COATS = ["brown", "grey_flea", "roan_red"]
    CSH = ast.literal_eval(re.search(r"^CCTV_SHARES = (\{.*?\})", src, re.M).group(1))
    CWT = {**WT, **ast.literal_eval(re.search(r"^CCTV_WEIGHTS = \{\*\*WEIGHTS, (.*?)\}", src, re.M).group(1).join("{}"))}
    BEH = {"feeding": .25, "resting": .22, "lying": .20, "moving": .10, "unstable": .15, "other": .08}
    LYING_LATERAL = 0.30                                                # of the lying frames
    PATTERNS = {"none": .60, "tobiano": .08, "overo": .08, "sabino": .08, "leopard": .08, "blanket": .08}
    CLIP_SHARE = float(opt.get("--clip-share", 0.25))
    n_iid = int(round(n * float(opt.get("--val-iid", 0.05)))); n_ood = int(round(n * float(opt.get("--val-ood", 0.10)))); n_tr = n - n_iid - n_ood
    splits = ["train"] * n_tr + ["val_iid"] * n_iid + ["val_ood"] * n_ood
    lp = light_probs(CSH, CWT)
    tr_stalls = [s for s in range(1, 26) if s not in HO_STALLS]; tr_lights = {k: v for k, v in lp.items() if k not in HO_LIGHTS}
    tr_coats = {c: 1.0 for c in CS if c not in HO_COATS}               # flattened: every training coat equally often
    def draw_train(k, minimum):
        st = [tr_stalls[i % len(tr_stalls)] for i in range(k)]; rng.shuffle(st)
        return st, expand(quota(tr_lights, k, minimum)), expand(quota(tr_coats, k, 0))
    st_tr, li_tr, co_tr = draw_train(n_tr + n_iid, 3 if n >= 500 else 0)
    REF_SHARE = float(opt.get("--ref-share", 0.30))                   # v0.10: stall 26 (the box rebuilt from the real camera frames) in this share
    for i in rng.sample(range(len(st_tr)), int(round(REF_SHARE * len(st_tr)))): st_tr[i] = 26
    # val_ood: each frame gets one, two or all three held-out factors (half all three); the rest from the training pools
    st_o, li_o, co_o = [], [], []
    for i in range(n_ood):
        k = rng.random(); which = {"stall", "light", "coat"} if k < 0.5 else set(rng.sample(["stall", "light", "coat"], rng.choice([1, 2])))
        st_o.append(rng.choice(HO_STALLS) if "stall" in which else rng.choice(tr_stalls))
        li_o.append(rng.choice(HO_LIGHTS) if "light" in which else rng.choices(list(tr_lights), weights=list(tr_lights.values()))[0])
        co_o.append(rng.choice(HO_COATS) if "coat" in which else rng.choice(list(tr_coats)))
    stalls, lights, coats = st_tr + st_o, li_tr + li_o, co_tr + co_o
    # behaviour classes -> pose source (base pose or clip snapshot)
    beh = expand(quota(BEH, n)); use = collections.Counter()
    poses = []
    for c in beh:
        if rng.random() < CLIP_SHARE and [x for x in bh.CLIPS_OF[c] if x != "roll"]:
            cands = [x for x in bh.CLIPS_OF[c] if x != "roll"]                # v0.10: no rolling snapshots (on the back, legs up)
            if c == "lying": cands = [x for x in cands if (bh.LYING_SUB.get(x, "sternal") == "lateral") == (rng.random() < LYING_LATERAL)] or cands
            k = min(cands, key=lambda x: (use["clip:" + x], rng.random())); use["clip:" + k] += 1; poses.append(dict(clip=k))
        else:
            cands = [b for b in bh.BASES_OF[c] if b in bp.ORDER and not b.startswith("roll")]     # rolling only as clip snapshots
            if c == "lying": cands = [x for x in cands if (bh.LYING_SUB.get(x, "sternal") == "lateral") == (rng.random() < LYING_LATERAL)] or cands
            k = min(cands, key=lambda x: (use[x], rng.random())); use[k] += 1; poses.append(dict(base=k))
    lenses = ["cctv"] * (n - int(round(n * 0.08))) + ["fisheye"] * int(round(n * 0.08)); rng.shuffle(lenses)
    aspects = ["16:9"] * (n - n // 4) + ["4:3"] * (n // 4); rng.shuffle(aspects)
    pats = expand(quota(PATTERNS, n))
    plan = []
    for i in range(n):
        e = dict(profile="cctv", split=splits[i], stall=stalls[i], light=lights[i], coat=coats[i], behaviour=beh[i], lens=lenses[i], aspect=aspects[i], **poses[i])
        if coats[i] not in NO_PATTERN and pats[i] != "none": e["pattern"] = pats[i]
        plan.append(e)
    order = list(range(n)); rng.shuffle(order); plan = [plan[i] for i in order]   # mix the splits over the chunks
    for e in plan:
        if e["split"] == "train": assert e["stall"] not in HO_STALLS and e["light"] not in HO_LIGHTS and e["coat"] not in HO_COATS
    ir = sum(1 for e in plan if e["light"].startswith("night_ir")) / n
    print("splits", collections.Counter(e["split"] for e in plan), "IR share", round(ir, 3))
    print("behaviour", collections.Counter(e["behaviour"] for e in plan), "clip frames", sum("clip" in e for e in plan))

os.makedirs(out, exist_ok=True); json.dump(plan, open(f"{out}/plan_all.json", "w"), indent=0)
for c in range((n + CHUNK - 1) // CHUNK): json.dump(plan[c * CHUNK:(c + 1) * CHUNK], open(f"{out}/plan_{c + 1:02d}.json", "w"))
C = collections.Counter
summ = dict(profile=PROFILE, n=n, seed=seed, stalls=C(e["stall"] for e in plan), lights=C(e["light"] for e in plan), coats=C(e["coat"] for e in plan),
            lens=C(e.get("lens") for e in plan), aspect=C(e.get("aspect") for e in plan), split=C(e.get("split", "train") for e in plan),
            behaviour=C(e.get("behaviour") for e in plan), base=C(e.get("base") for e in plan if "base" in e), clip=C(e.get("clip") for e in plan if "clip" in e),
            pattern=C(e.get("pattern", "none") for e in plan))
json.dump({k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in summ.items()}, open(f"{out}/plan_summary.json", "w"), indent=1, default=str)
print("min coat", min(summ["coats"].values()), "min light", min(summ["lights"].values()), "stall counts", sorted(set(summ["stalls"].values())))
