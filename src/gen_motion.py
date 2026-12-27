# v0.11m motion series: executed inside gen.py (exec, same globals) when gen.py gets `--motion <plan.json>` (scripts/make_motion_plan.py).
# Every series = one stall template, one ring camera position, one horse, 30-40 frames at the plan's fps, with continuous motion from
# motion.py (IK legs, planted hooves, walk / turn / back / on-spot / weight shift / paw / point / sniff while walking; moving head, ears, tail).
# Per try: plan the motion (pure Python) -> geometry pass (pose every frame, checks below, no render) -> props, light, ray-cast zone mask
# -> label pass -> render pass. Checks (thresholds in px of a 1920 px wide frame; our frames are 640 px wide, so px * 1920 / W):
#   inside the stall (fits), posecheck LIMITS, planted hooves on the floor (|sole z| <= 1.5 cm) and not sliding (<= 1.0 cm between frames of
#   the same stance), swinging hooves not under the floor, no two identical frames (key point hash), mean displacement of the 22 GT points
#   >= 1.5 px per frame, at least one hoof moving >= 2 px over every 2 frames, all labelled points inside the zone mask.
# Failures -> a new try (new motion, same scene spec); counts go to <out>/motion_stats.json. After render: md5 of every raw frame (duplicates).
import motion as mo, hashlib, collections, legqa
# v0.11m2 leg QA (legqa.py): every geometry-pass frame is measured (bone length vs rest for every leg deform bone, knee / hock / fetlock
# angles vs legqa.LIMITS, hoof-to-hoof and left / right cannon gaps). NOCTA_LEGQA=enforce (default) rejects the motion try on any broken
# rule; =log only records the numbers (used to measure the old v11m data with NOCTA_LEGFIX=0).
LEGQA = os.environ.get("NOCTA_LEGQA", "enforce")
assert LIGHTING and "stalls" in FEATURES and MODEL == "rig"
SER = json.load(open(opt["--motion"])); MSTATS = collections.Counter(); MREJ = collections.defaultdict(collections.Counter)
TH = dict(mean_disp_px=1.5, hoof_2f_px=2.0, sole_z_m=0.015, slip_m=0.010, legs_moving_px=5.0, ref_width=1920)
if os.environ.get("NOCTA_MDIAG"): TH.update(mean_disp_px=0.0, hoof_2f_px=0.0); LEGQA = "log"   # high-fps leg QA diagnosis (dry runs)
HOOF_KP = [mo.KP[f] for f in mo.HOOVES]
img_md5 = {}
REPOSE37 = os.environ.get("NOCTA_REPOSE37") == "1"                   # K3: re-pose a finished plan, write truth37/ only (no render)
def write_truth37(name, lab, lx, mk, extra=None):
    """truth37/<frame>.json: the 22 labelled points (x, y, v as in labels/) + the 15 S37 extras (x, y, v, true x/y, reason).
    Coordinates in px of the generated frame; v by the same rules as the 22 (spec section 3)."""
    os.makedirs(f"{out}/truth37", exist_ok=True)
    def pts(names, L):
        r = []
        for j, n in enumerate(names):
            x, y, v = L["kp"][j]; t = L["true_xy"].get(n)
            r.append(dict(name=n, x=round(float(x), 4), y=round(float(y), 4), v=int(v), true=None if t is None else [round(float(t[0]), 4), round(float(t[1]), 4)],
                          reason=L["reasons"].get(n) or "visible"))
        return r
    json.dump(dict(image=name, size=[ns.W, ns.H], vertex_box=[round(float(b), 3) for b in lab["box"]] if lab.get("box") else None,
                   points22=pts(ns.KPT, lab), extra=pts(ns.KPT_EXTRA, lx) if lx else None, **(extra or {})), open(f"{out}/truth37/{name}.json", "w"), indent=1)
HEADCAM = os.environ.get("NOCTA_HEADCAM") == "1"                    # v0.12 QA: extra close-up of the head from the frame camera's direction
def headcam(sc, cam, K, name):
    """Render a 320 px close-up of the head as seen from the CCTV camera's side (same direction, 1.4 m away), to <out>/headcam/."""
    from mathutils import Vector
    tg = (Vector(K["nose"]) + Vector(K["l_eye"]) + Vector(K["r_eye"]) + Vector(K["neck"])) / 4
    d = (tg - cam.location).normalized(); pos = tg - d * 1.4
    cd = bpy.data.cameras.new("_headcam"); cd.lens_unit = 'FOV'; cd.angle = math.radians(40); c2 = bpy.data.objects.new("_headcam", cd); sc.collection.objects.link(c2)
    c2.location = pos; c2.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    old = (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage)
    sc.camera = c2; sc.render.resolution_x = sc.render.resolution_y = 320; sc.render.resolution_percentage = 100
    os.makedirs(f"{out}/headcam", exist_ok=True); ns.render(sc, f"{out}/headcam/{name}.png")
    sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = old
    bpy.data.objects.remove(c2); bpy.data.cameras.remove(cd)
def motion_try(mrng):
    """Plan a motion and run the geometry checks in the current scene. Returns a reason string (rejected) or a dict of results."""
    MP = mo.plan(mrng, nf, fps, homes, foot2d, lambda xy, m: st_.fits(xy, m), box, cam_xy=(cam.location.x, cam.location.y), script=sp.get("script"))
    if MP is None: return "plan_leaves_stall"
    # ---- geometry pass
    sx_ = 1920.0 / ns.W; K2, soles_all, why = [], [], None; LQ = []
    for f in range(nf):
        K, so = mo.pose_frame(horse, MP["frames"][f], MP["prev"][f]); fr = MP["frames"][f]
        lq = legqa.measure(horse); lbad = legqa.check(lq, ns.INFO[horse]["s0"]); lq["bad"] = lbad; LQ.append(lq)
        if lbad and LEGQA == "enforce": why = "leg_" + lbad[0].split(":")[0] + ":" + lbad[0].split(":", 1)[1] + f":f{f}:{fr['activity']}"; break
        if not st_.fits(ns.INFO[horse].get("xy"), WALL_MARGIN + 0.02): why = "wall"; break
        if posecheck.bad(K): why = "posecheck:" + ",".join(posecheck.bad(K)); break
        for h in mo.HOOVES:
            ft = fr["feet"][h]
            if ft["planted"] and abs(so[h]["z"] - ns.INFO[horse]["motion"]["sole0"][h]) > TH["sole_z_m"]: why = f"sole_z:{h}:{so[h]['z']:.3f}:f{f}:{fr['activity']}"; break
            if not ft["planted"] and so[h]["z"] < -0.012: why = f"sink:{h}"; break
        if why: break
        pts = {k: ns.project(cam, tuple(K[k])) for k in ns.KPT}
        if any(v is None for v in pts.values()): why = "unprojectable"; break
        K2.append(pts); soles_all.append(so)
    if why: return why
    # slip of planted hooves between consecutive frames of the same stance
    slip_max = 0.0
    for f in range(1, nf):
        for h in mo.HOOVES:
            a_, b_ = MP["frames"][f - 1]["feet"][h], MP["frames"][f]["feet"][h]
            if a_["planted"] and b_["planted"] and math.hypot(a_["T"][0] - b_["T"][0], a_["T"][1] - b_["T"][1]) < 0.05:
                d_ = math.hypot(soles_all[f][h]["low_xy"][0] - soles_all[f - 1][h]["low_xy"][0], soles_all[f][h]["low_xy"][1] - soles_all[f - 1][h]["low_xy"][1]); slip_max = max(slip_max, d_)
    if slip_max > TH["slip_m"]: return "slip"
    A = np.array([[K2[f][k] for k in ns.KPT] for f in range(nf)]) * sx_          # nf x 22 x 2, in 1920-px units
    disp = np.linalg.norm(A[1:] - A[:-1], axis=2); mean_disp = disp.mean(axis=1)
    hi = [ns.KPT.index(k) for k in HOOF_KP]; hoof2 = np.linalg.norm(A[2:, hi] - A[:-2, hi], axis=2).max(axis=1)
    khash = [hashlib.md5(np.round(A[f] / sx_, 1).tobytes()).hexdigest() for f in range(nf)]
    if len(set(khash)) < nf: return "duplicate_pose"
    if mean_disp.min() < TH["mean_disp_px"]: return "mean_disp"
    if hoof2.min() < TH["hoof_2f_px"]: return "hoof_still"
    return dict(MP=MP, K2=K2, soles_all=soles_all, slip_max=slip_max, A=A, mean_disp=mean_disp, hi=hi, hoof2=hoof2, LQ=LQ)
def legqa_summary(LQ):
    st = [legqa.max_stretch(q)[0] for q in LQ]
    return dict(max_stretch=round(max(st), 4), frames_stretch_gt1pct=sum(1 for v in st if v > legqa.STRETCH_TOL), frames_bad=sum(1 for q in LQ if q["bad"]),
                angle_min={j: min(q["ang"][j] for q in LQ) for j in LQ[0]["ang"]}, angle_max={j: max(q["ang"][j] for q in LQ) for j in LQ[0]["ang"]},
                hoof_gap_min=min(q["hoof_gap"] for q in LQ), cannon_gap_min=min(q["cannon_gap"] for q in LQ))
for sp in SER:
    nf = sp["nframes"]; fps = sp.get("fps", 5.0); ok_series = False
    for tries in range(1, 41):
        MSTATS["tries"] += 1
        rng = RNG("motion", sp["id"], tries); mrng = RNG("motion_plan", sp["id"], tries)
        PL.clear(); PL.update({k: sp[k] for k in ("stall", "light", "coat", "lens", "aspect", "ring_az", "ring_jit", "height_range") if k in sp}); PERSON[0] = None
        sc, cam, night, size = build_scene(rng, 0); fl = {}
        look = vr.horse_look(rng, coat=sp["coat"], **({"pattern": "none"} if sp["coat"] in __import__("coats").NO_PATTERN else {})); SCENE["horse"] = look
        rug = look["rug"]; fl["rug"] = rug is not None
        horse = ns.build_horse_rig("horse", scale=look["scale"], coat=look["coat"], rug=rug, look=look)
        homes, foot2d = mo.setup(horse)
        st_ = STALL[0]; box = (st_.cx, st_.cy, 2 * st_.hx, 2 * st_.hy)
        if os.environ.get("NOCTA_MDUMP"):                          # planner test fixture (scripts/tools/motion_sim.py): no render
            import pickle
            pickle.dump(dict(homes=homes, foot2d=np.asarray(foot2d), core_edges=[(tuple(map(float, e0)), tuple(map(float, e1))) for e0, e1 in st_.core_edges],
                             box=box, k_scale=mo.K_SCALE[0], wall_margin=WALL_MARGIN, cam_xy=(cam.location.x, cam.location.y), spec=sp,
                             s0=ns.INFO[horse]["s0"]), open(os.environ["NOCTA_MDUMP"], "wb"))
            print("MDUMP", os.environ["NOCTA_MDUMP"], flush=True); sys.exit(0)
        for mtry in range(int(os.environ.get("NOCTA_MTRY0", "0")), 14):                                     # motion re-tries in the same scene (cheap: no scene rebuild)
            res = motion_try(RNG("motion_plan", sp["id"], tries, mtry))
            if isinstance(res, dict): break
            MREJ[sp["id"]][res.split(":")[0]] += 1; MSTATS["motion_tries"] += 1
            if os.environ.get("NOCTA_MDEBUG"): print("REJECT", sp["id"], tries, mtry, res, flush=True)
        else: continue
        MP, K2, soles_all, slip_max, A, mean_disp, hi, hoof2, LQ = (res[k] for k in ("MP", "K2", "soles_all", "slip_max", "A", "mean_disp", "hi", "hoof2", "LQ"))
        LQS = legqa_summary(LQ)
        if DRY:
            json.dump(dict(series=sp["id"], tries=tries, script=MP["script"], params=MP["params"], legqa=LQS, frames=[dict(frame=f, activity=MP["frames"][f]["activity"], t=MP["frames"][f]["t"], body=MP["frames"][f]["body"], feet={h: MP["frames"][f]["feet"][h]["phase"] for h in mo.HOOVES},
                      kp2d={k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in K2[f].items()}, **LQ[f]) for f in range(nf)]),
                      open(f"{out}/dry_seq_{sp['id']:03d}.json", "w"), indent=1)                                                  # geometry check only (planner tuning): no props, labels or render
            print("DRY OK", sp["id"], "tries", tries, "script", MP["script"], "mean_disp min/mean", round(float(mean_disp.min()), 2), round(float(mean_disp.mean()), 2),
                  "hoof2 min", round(float(hoof2.min()), 2), "slip", round(slip_max, 4), "support", dict(collections.Counter(fr["support"] for fr in MP["frames"])),
                  "rejects", dict(MREJ[sp["id"]]), "legqa", {k: LQS[k] for k in ("max_stretch", "frames_stretch_gt1pct", "frames_bad", "hoof_gap_min", "cannon_gap_min")}, flush=True); ok_series = True; MSTATS["series_ok"] += 1; break
        # ---- scene props (they keep clear of the hooves and the body path), light, zone mask
        avoid = [(fr["feet"][h]["T"][0], fr["feet"][h]["T"][1], 0.3) for fr in MP["frames"][::2] for h in mo.HOOVES] + [(fr["body"][0], fr["body"][1], 0.8) for fr in MP["frames"][::3]]
        from mathutils import Vector as _V
        Km, _ = mo.pose_frame(horse, MP["frames"][nf // 2]); FOCUS[0] = sum([_V(Km[k]) for k in ("withers", "croup", "l_shoulder", "r_shoulder", "l_stifle", "r_stifle")], _V()) / 6
        add_distractors(rng, size, fl, avoid); bpy.context.view_layer.update()
        mk = st_.zone_mask_rays(cam); mask = Image.fromarray(mk)
        # ---- label pass
        labs = []; out_zone = 0; why = None; labx = []
        for f in range(nf):
            K, so = mo.pose_frame(horse, MP["frames"][f], MP["prev"][f]); lab = ns.label_horse(sc, cam, horse, K, mask=mk)
            if REPOSE37: labx.append(ns.label_extra(sc, cam, horse, mask=mk))      # S37 extras of the same pose (K3)
            if not ns.valid(lab): why = "label"; break
            out_zone += sum(1 for k, t_ in lab["true_xy"].items() if t_ is not None and 0 <= t_[0] < ns.W and 0 <= t_[1] < ns.H and mk[int(t_[1]), int(t_[0])] == 0)
            labs.append((K, lab))
        if why: MREJ[sp["id"]][why] += 1; continue
        if out_zone: MREJ[sp["id"]]["points_outside_zone_mask(kept)"] += out_zone
        if REPOSE37:                                               # K3 re-pose: labels of all 37 points, no render
            sid = f"seq_{sp['id']:03d}"; os.makedirs(f"{out}/truth37", exist_ok=True)
            for f in range(nf):
                write_truth37(f"{sid}_f{f:03d}", labs[f][1], labx[f], mk, extra=dict(series=sid, frame=f, tries=tries, activity=MP["frames"][f]["activity"]))
            print("REPOSE", sid, nf, "frames, tries", tries, flush=True); ok_series = True; MSTATS["series_ok"] += 1; break
        # ---- render pass
        sid = f"seq_{sp['id']:03d}"; q = 95; frames = []; rng_dup = 0
        for f in range(nf):
            fr = MP["frames"][f]; K, so = mo.pose_frame(horse, fr, MP["prev"][f]); lab = ns.label_horse(sc, cam, horse, K, mask=mk)
            name = f"{sid}_f{f:03d}"; ffl = dict(fl)
            if ns.KPT_EXTRA_ON: write_truth37(name, lab, ns.label_extra(sc, cam, horse, mask=mk), mk)
            raw = render_checks(sc, horse, K, lab, mk, name, ffl, ae=False, vis=CHECK_VIS, salt=f)
            im = finish_frame(raw, ffl, salt=f)
            h5 = hashlib.md5(np.asarray(raw).tobytes()).hexdigest()
            if h5 in img_md5: rng_dup += 1; ffl["duplicate_of"] = img_md5[h5]
            img_md5[h5] = name
            m = write_frame(name, im, mask, mk, lab, q, f"{sid} {fr['activity']} t={f / fps:.1f}s sup={fr['support']}", ffl)
            if HEADCAM: headcam(sc, cam, K, name)
            hm = [round(float(np.linalg.norm(A[f, hi[j]] - A[f - 1, hi[j]])), 2) if f else None for j in range(4)]
            feet_ = {h: dict(planted=fr["feet"][h]["planted"], toe_rest=fr["feet"][h]["toe_rest"], phase=fr["feet"][h]["phase"], sole_z=round(so[h]["z"], 4)) for h in mo.HOOVES}
            meta.append(dict(image=name, series=sid, split=sp.get("split", "train"), frame=f, t=round(f / fps, 3), clip=fr["activity"], pose=fr["activity"],
                             activity=fr["activity"], behaviour=fr["behaviour"], moving=fr["moving"], support=fr["support"], posture="standing", actions=[fr["activity"]],
                             hoof_disp_px1920=hm, legqa=dict(max_stretch=round(legqa.max_stretch(LQ[f])[0], 4), worst_bone=legqa.max_stretch(LQ[f])[1], ang=LQ[f]["ang"],
                                                             hoof_gap=LQ[f]["hoof_gap"], cannon_gap=LQ[f]["cannon_gap"], bad=LQ[f]["bad"]), legs_moving=bool(f and max(hm) > TH["legs_moving_px"]), mean_kpt_disp_px1920=round(float(mean_disp[f - 1]), 2) if f else None,
                             feet=feet_, body=[round(fr["body"][0], 3), round(fr["body"][1], 3), round(math.degrees(fr["body"][2]) % 360, 1)],
                             night=night, model=MODEL, camera=dict(CAMSPEC), scene=dict(SCENE), size=[ns.W, ns.H], **stall_fields(), crop=None, plan=dict(PL), **m, **ffl))
            frames.append(name)
        json.dump(dict(series=sid, what=sp.get("what", ""), fps=fps, frames=frames, script=MP["script"], gait=MP["params"], tries=tries,
                       mean_kpt_disp_px1920=dict(min=round(float(mean_disp.min()), 2), mean=round(float(mean_disp.mean()), 2)),
                       hoof_2frame_px1920_min=round(float(hoof2.min()), 2), legqa=LQS, slip_max_m=round(slip_max, 4), support=collections.Counter(fr["support"] for fr in MP["frames"]),
                       activity=collections.Counter(fr["activity"] for fr in MP["frames"]), duplicate_images=rng_dup, camera=dict(CAMSPEC)),
                  open(f"{out}/clips/{sid}.json", "w"), indent=1, default=int)
        print("SERIES", sid, nf, "frames, tries", tries, "script", MP["script"], "rejects", dict(MREJ[sp["id"]]), flush=True); ok_series = True; MSTATS["series_ok"] += 1
        json.dump(meta, open(f"{out}/meta_series_{seed:02d}.json", "w"), indent=1); break
    if not ok_series: print("SERIES FAILED", sp["id"], dict(MREJ[sp["id"]]), flush=True); MSTATS["series_failed"] += 1
json.dump(meta, open(f"{out}/meta_series_{seed:02d}.json", "w"), indent=1)
json.dump(dict(stats=MSTATS, rejects={str(k): v for k, v in MREJ.items()}, thresholds=TH, mild=__import__("cctv_degrade").MILD if MILD else None),
          open(f"{out}/motion_stats.json", "w"), indent=1)
print("DONE motion", dict(MSTATS))
