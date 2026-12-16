"""Apply the S37 edits to a src/gen_motion.py (the current one, or the v0.11m2 one from git for the re-pose).

Edits (text replacement, each must match exactly once):
  1. label pass: also label the 15 S37 extra points (ns.label_extra) of the same pose;
  2. NOCTA_REPOSE37=1: after the label pass write <out>/truth37/<frame>.json (S22 label + extras) and skip props-free render
     (props, light and zone mask are still built, exactly as in a normal run, because they occlude points and use the random streams);
  3. normal render runs: truth37/<frame>.json is written next to truth/ for every rendered frame.
Usage: python scripts/k3/patch_gen_motion.py <gen_motion.py> [--check]
"""
import sys

EDITS = [
    ("""        labs = []; out_zone = 0; why = None
        for f in range(nf):
            K, so = mo.pose_frame(horse, MP["frames"][f], MP["prev"][f]); lab = ns.label_horse(sc, cam, horse, K, mask=mk)
            if not ns.valid(lab): why = "label"; break""",
     """        labs = []; out_zone = 0; why = None; labx = []
        for f in range(nf):
            K, so = mo.pose_frame(horse, MP["frames"][f], MP["prev"][f]); lab = ns.label_horse(sc, cam, horse, K, mask=mk)
            if REPOSE37: labx.append(ns.label_extra(sc, cam, horse, mask=mk))      # S37 extras of the same pose (K3)
            if not ns.valid(lab): why = "label"; break"""),
    ("""        if out_zone: MREJ[sp["id"]]["points_outside_zone_mask(kept)"] += out_zone""",
     """        if out_zone: MREJ[sp["id"]]["points_outside_zone_mask(kept)"] += out_zone
        if REPOSE37:                                               # K3 re-pose: labels of all 37 points, no render
            sid = f"seq_{sp['id']:03d}"; os.makedirs(f"{out}/truth37", exist_ok=True)
            for f in range(nf):
                write_truth37(f"{sid}_f{f:03d}", labs[f][1], labx[f], mk, extra=dict(series=sid, frame=f, tries=tries, activity=MP["frames"][f]["activity"]))
            print("REPOSE", sid, nf, "frames, tries", tries, flush=True); ok_series = True; MSTATS["series_ok"] += 1; break"""),
    ("""            raw = render_checks(sc, horse, K, lab, mk, name, ffl, ae=False, vis=CHECK_VIS, salt=f)
            im = finish_frame(raw, ffl, salt=f)
            h5 = hashlib.md5""",
     """            if ns.KPT_EXTRA_ON: write_truth37(name, lab, ns.label_extra(sc, cam, horse, mask=mk), mk)
            raw = render_checks(sc, horse, K, lab, mk, name, ffl, ae=False, vis=CHECK_VIS, salt=f)
            im = finish_frame(raw, ffl, salt=f)
            h5 = hashlib.md5"""),
    ("""img_md5 = {}
def motion_try(mrng):""",
     """img_md5 = {}
REPOSE37 = os.environ.get("NOCTA_REPOSE37") == "1"                   # K3: re-pose a finished plan, write truth37/ only (no render)
def write_truth37(name, lab, lx, mk, extra=None):
    \"\"\"truth37/<frame>.json: the 22 labelled points (x, y, v as in labels/) + the 15 S37 extras (x, y, v, true x/y, reason).
    Coordinates in px of the generated frame; v by the same rules as the 22 (spec section 3).\"\"\"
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
def motion_try(mrng):"""),
]


def patch(text):
    for old, new in EDITS:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"edit target found {n} times:\n{old[:200]}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    p = sys.argv[1]
    t = patch(open(p).read())
    if "--check" not in sys.argv:
        open(p, "w").write(t)
    print("patched", p)
