"""D2: validate converted external labels (convert_external output) and draw QA overlay sheets.

Checks per instance (counts per source, JSON report):
  format   : 71 numbers per line, coords in [0, 1], v in {0,1,2}, v=0 <=> (0, 0), one mask line per label line
  sanity   : v>0 at (0,0), schema_mask=0 with v>0, duplicated visible coordinates, keypoints outside bbox (+5 %)
  bones    : 2D bone-length ratios vs reference (PFERD 3D markers, optional NOCTALO synthetic labels);
             a ratio whose source median differs from the reference by > 25 % is flagged [ENGINEERING ESTIMATE]
  L/R      : (a) single-eye facing test: horse facing right in the image (nose/head right of tail/hind) shows its
                 RIGHT side, so the one visible eye must be r_eye; (b) for sources with an occlusion flag the
                 visible eye side should also have more v=2 limb points than the other side
Overlays: --sheet SOURCE=IMAGE_ROOT draws 24 random + 24 worst instances (NOCTALO index + short name, spec
skeleton, bbox). IMAGE_ROOT/<source_image> must exist (Mac: data/external/...). Mu2020 can read from the zip.

Usage: python -I validate_external.py --labels out_labels/aptv2 out_labels/horse30 ... --reference pferd_reference.json
       --report d2_report.json [--sheet horse30=/path/horse10] [--sheet-dir out/] [--noctalo-labels dir]
"""
import argparse
import json
import math
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

NOCTALO22 = ["l_eye", "r_eye", "nose", "neck", "tail_base", "l_shoulder", "l_carpus", "l_front_hoof",
             "r_shoulder", "r_carpus", "r_front_hoof", "l_stifle", "l_hock", "l_hind_hoof", "r_stifle",
             "r_hock", "r_hind_hoof", "l_ear", "r_ear", "withers", "croup", "tail_tip"]
SHORT = ["lEye", "rEye", "nose", "poll", "tBase", "lSho", "lCar", "lFHf", "rSho", "rCar", "rFHf", "lSti", "lHoc",
         "lHHf", "rSti", "rHoc", "rHHf", "lEar", "rEar", "with", "crp", "tTip"]
K = 22
SKELETON = [(2, 0), (2, 1), (0, 1), (0, 17), (1, 18), (17, 3), (18, 3), (2, 3), (3, 19), (19, 20), (20, 4),
            (4, 21), (19, 5), (5, 6), (6, 7), (19, 8), (8, 9), (9, 10), (20, 11), (11, 12), (12, 13),
            (20, 14), (14, 15), (15, 16)]
LEFT = [0, 5, 6, 7, 11, 12, 13, 17]
RIGHT = [1, 8, 9, 10, 14, 15, 16, 18]
# ratio name -> list of ((a, b), (c, d)) alternatives (left side, right side); key into the PFERD reference
RATIOS = {
    "front_shoulder_carpus__carpus_hoof": [((5, 6), (6, 7)), ((8, 9), (9, 10))],
    "hind_stifle_hock__hock_hoof": [((11, 12), (12, 13)), ((14, 15), (15, 16))],
    "eye_nose__eye_ear": [((0, 2), (0, 17)), ((1, 2), (1, 18))],
    "withers_tailbase__front_carpus_hoof": [((19, 4), (6, 7)), ((19, 4), (9, 10))],
    "shoulder_hoof__stifle_hoof": [((5, 7), (11, 13)), ((8, 10), (14, 16))],
}
# NOCTALO synthetic value measured on v0.10s labels (keypoint_mapping.md finding 2: 1.90, 2,041 legs)
NOCTALO_QUOTED = {"front_shoulder_carpus__carpus_hoof": 1.90}
OCCLUSION_FLAG_SOURCES = {"aptv2", "ap10k", "mu2020"}  # sources whose v=1 means "labelled, occluded"
THRESH = 0.25


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def median(v):
    v = sorted(v)
    n = len(v)
    return None if n == 0 else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))


def pct(v, q):
    v = sorted(v)
    return None if not v else v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def facing(k):
    """+1 = head to the right of the tail in the image, -1 = left, None = unknown."""
    vis = lambda i: k[i][2] > 0
    front = [k[i][0] for i in (2,) if vis(i)] or [k[i][0] for i in (0, 1, 17, 18, 3) if vis(i)]
    back = [k[i][0] for i in (4,) if vis(i)] or [k[i][0] for i in (11, 12, 13, 14, 15, 16, 20) if vis(i)]
    if not front or not back:
        return None
    d = sum(front) / len(front) - sum(back) / len(back)
    return None if d == 0 else (1 if d > 0 else -1)


def check_instance(k, mask, bbox, source):
    """k: 22 x [x, y, v] px. Returns dict of flags and per-ratio values."""
    f = Counter()
    vis = [i for i in range(K) if k[i][2] > 0]
    for i in range(K):
        x, y, v = k[i]
        if v > 0 and x == 0 and y == 0:
            f["v_pos_at_origin"] += 1
        if mask[i] == 0 and v > 0:
            f["mask0_but_visible"] += 1
    seen = Counter((round(k[i][0], 2), round(k[i][1], 2)) for i in vis)
    f["duplicate_coords"] = sum(c - 1 for c in seen.values() if c > 1)
    bx, by, bw, bh = bbox
    mx, my = 0.05 * bw, 0.05 * bh
    f["outside_bbox"] = sum(1 for i in vis if not (bx - mx <= k[i][0] <= bx + bw + mx and by - my <= k[i][1] <= by + bh + my))
    ratios = {}
    for name, alts in RATIOS.items():
        vals = []
        for (a, b), (c, d) in alts:
            if all(k[j][2] > 0 for j in (a, b, c, d)):
                den = dist(k[c], k[d])
                if den > 2.0:
                    vals.append(dist(k[a], k[b]) / den)
        if vals:
            ratios[name] = vals
    lr = None
    le, re_ = k[0][2] == 2, k[1][2] == 2
    if le != re_:
        fc = facing(k)
        if fc is not None:
            expect_right = fc > 0
            lr = (re_ == expect_right)
            if not lr:
                f["lr_eye_facing_inconsistent"] += 1
    vis_side = None
    if source in OCCLUSION_FLAG_SOURCES and le != re_:
        nl = sum(1 for i in LEFT[1:7] if k[i][2] == 2)
        nr = sum(1 for i in RIGHT[1:7] if k[i][2] == 2)
        if nl != nr:
            vis_side = (nl > nr) == le
            if not vis_side:
                f["lr_eye_limb_visibility_inconsistent"] += 1
    return f, ratios, lr, vis_side


def check_txt(label_dir):
    """Format checks on labels/<split>/*.txt + masks."""
    c = Counter()
    for lf in sorted(Path(label_dir).glob("labels/*/*.txt")):
        lines = [l for l in lf.read_text().splitlines() if l.strip()]
        mf = Path(label_dir) / "masks" / lf.parent.name / lf.name
        ml = [l for l in mf.read_text().splitlines() if l.strip()] if mf.exists() else []
        c["files"] += 1
        if len(ml) != len(lines):
            c["mask_line_count_mismatch"] += 1
        for j, l in enumerate(lines):
            p = l.split()
            c["lines"] += 1
            if len(p) != 71:
                c["not_71_numbers"] += 1
                continue
            vals = [float(x) for x in p[1:5]] + [float(p[5 + 3 * i + t]) for i in range(K) for t in (0, 1)]
            if any(v < 0 or v > 1 for v in vals):
                c["coord_outside_0_1"] += 1
            vv = [p[7 + 3 * i] for i in range(K)]
            if any(v not in ("0", "1", "2") for v in vv):
                c["bad_v"] += 1
            for i in range(K):
                x, y, v = float(p[5 + 3 * i]), float(p[6 + 3 * i]), int(vv[i]) if vv[i].isdigit() else -1
                if v == 0 and (x != 0 or y != 0):
                    c["v0_with_coords"] += 1
                if v > 0 and x == 0 and y == 0:
                    c["v_pos_at_origin_txt"] += 1
                if ml and j < len(ml) and ml[j].split()[i] == "0" and v > 0:
                    c["mask0_but_visible_txt"] += 1
    return dict(c)


def load_noctalo_labels(d):
    """NOCTALO synthetic YOLO labels (labels/*/*.txt, normalised; image size unknown -> ratios on 640x480)."""
    out = defaultdict(list)
    for lf in Path(d).rglob("*.txt"):
        for l in lf.read_text().splitlines():
            p = l.split()
            if len(p) != 71:
                continue
            k = [[float(p[5 + 3 * i]) * 640, float(p[6 + 3 * i]) * 480, int(float(p[7 + 3 * i]))] for i in range(K)]
            _, r, _, _ = check_instance(k, [1] * K, [0, 0, 640, 480], "noctalo")
            for n, v in r.items():
                out[n] += v
    return out


def validate(label_dirs, reference, noctalo=None):
    ref = {n: reference["ratios"][n]["pooled"][0] for n in RATIOS if n in reference.get("ratios", {})}
    report = {"threshold": THRESH, "reference": {"pferd_3d_median": ref, "noctalo_quoted": NOCTALO_QUOTED},
              "sources": {}}
    if noctalo:
        report["reference"]["noctalo_labels_median"] = {n: median(v) for n, v in noctalo.items()}
    inst_scores = {}
    for d in label_dirs:
        d = Path(d)
        recs = [json.loads(p.read_text()) for p in sorted((d / "truth_ext").glob("*.json"))]
        if not recs:
            continue
        src = recs[0]["source"]
        flags = Counter()
        ratios = defaultdict(list)
        lr = Counter()
        vs = Counter()
        perpoint_mask = Counter()
        perpoint_vis = Counter()
        ninst = 0
        extra = Counter()
        scores = []
        for r in recs:
            for j, ins in enumerate(r["instances"]):
                ninst += 1
                k, m = ins["keypoints_px"], ins["schema_mask"]
                for i in range(K):
                    perpoint_mask[i] += m[i]
                    perpoint_vis[i] += k[i][2] > 0
                f, rr, l, v = check_instance(k, m, ins["bbox_xywh_px"], src)
                flags.update({a: b for a, b in f.items() if b})
                for n, vals in rr.items():
                    ratios[n] += vals
                if l is not None:
                    lr["consistent" if l else "inconsistent"] += 1
                if v is not None:
                    vs["consistent" if v else "inconsistent"] += 1
                if "category_matches_folder" in ins and not ins["category_matches_folder"]:
                    extra["aptv2_category_not_matching_folder"] += 1
                if sum(1 for p in k if p[2] > 0) == 0:
                    extra["box_only"] += 1
                s = sum(f.values())
                for n, vals in rr.items():
                    if n in ref and ref[n] > 0:
                        s += sum(abs(math.log(max(x, 1e-3) / ref[n])) for x in vals) / len(vals)
                scores.append((s, r["id"], j))
        inst_scores[src] = scores
        meds = {}
        for n, vals in ratios.items():
            md = median(vals)
            rv = ref.get(n)
            diff = None if (rv is None or md is None) else (md - rv) / rv
            meds[n] = {"median": md, "p25": pct(vals, 0.25), "p75": pct(vals, 0.75), "n": len(vals),
                       "ref_pferd": rv, "rel_diff_vs_pferd": diff,
                       "flag_gt_25pct": bool(diff is not None and abs(diff) > THRESH)}
            if noctalo and n in noctalo:
                nm = median(noctalo[n])
                meds[n]["ref_noctalo"] = nm
                meds[n]["rel_diff_vs_noctalo"] = (md - nm) / nm if nm else None
        report["sources"][src] = {
            "label_dir": str(d), "images": len(recs), "instances": ninst,
            "txt_format": check_txt(d), "instance_flags": dict(flags), "extra": dict(extra),
            "lr_eye_facing": dict(lr), "lr_eye_limb_visibility": dict(vs), "bone_ratios": meds,
            "per_point_schema": {NOCTALO22[i]: perpoint_mask[i] for i in range(K)},
            "per_point_visible": {NOCTALO22[i]: perpoint_vis[i] for i in range(K)},
        }
    return report, inst_scores


# ------------------------------------------------------------------ overlay sheets
COLORS = [(255, 80, 80), (80, 160, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]


def side_color(i):
    if i in LEFT:
        return (255, 90, 90)
    if i in RIGHT:
        return (90, 170, 255)
    return (255, 230, 0)


def open_image(root, rec):
    from PIL import Image
    p = Path(root) / rec["source_image"]
    if p.exists():
        return Image.open(p).convert("RGB")
    if str(root).endswith(".zip"):  # mu2020 zip
        z = zipfile.ZipFile(root)
        name = "horse_combineds5r5_texture/" + rec["source_image"]
        with z.open(name) as f:
            im = Image.open(f)
            im.load()
            return im.convert("RGB")
    return None


def draw_tile(im, rec, ins, tile=(320, 240), tag=""):
    from PIL import Image, ImageDraw, ImageFont
    x, y, w, h = ins["bbox_xywh_px"]
    pad = 0.08 * max(w, h)
    box = (max(0, int(x - pad)), max(0, int(y - pad)), min(im.width, int(x + w + pad)), min(im.height, int(y + h + pad)))
    crop = im.crop(box)
    s = min(tile[0] / max(1, crop.width), tile[1] / max(1, crop.height))
    crop = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))))
    t = Image.new("RGB", tile, (30, 30, 30))
    t.paste(crop, (0, 0))
    d = ImageDraw.Draw(t)
    font = ImageFont.load_default()
    tr = lambda px, py: ((px - box[0]) * s, (py - box[1]) * s)
    k = ins["keypoints_px"]
    d.rectangle([*tr(x, y), *tr(x + w, y + h)], outline=(0, 255, 0))
    for a, b in SKELETON:
        if k[a][2] > 0 and k[b][2] > 0:
            d.line([*tr(*k[a][:2]), *tr(*k[b][:2])], fill=side_color(a) if a in LEFT + RIGHT else side_color(b), width=1)
    for i in range(K):
        if k[i][2] > 0:
            px, py = tr(*k[i][:2])
            r = 3 if k[i][2] == 2 else 2
            d.ellipse([px - r, py - r, px + r, py + r], fill=side_color(i) if k[i][2] == 2 else None, outline=side_color(i))
            d.text((px + 3, py - 5), f"{i}{SHORT[i]}", fill=side_color(i), font=font)
    d.rectangle([0, tile[1] - 12, tile[0], tile[1]], fill=(0, 0, 0))
    d.text((2, tile[1] - 12), f"{tag} {rec['id'][-38:]}", fill=(255, 255, 255), font=font)
    return t


def make_sheet(label_dir, image_root, scores, out_path, n=24, seed=0, cols=8):
    from PIL import Image, ImageDraw
    recs = {p.stem: p for p in sorted((Path(label_dir) / "truth_ext").glob("*.json"))}
    rnd = random.Random(seed)
    has_img = {rid for rid, p in recs.items() if json.loads(p.read_text()).get("img_w") is not None}
    scores = [t for t in scores if t[1] in has_img]
    allinst = sorted((rid, j) for s, rid, j in scores)
    pick_r = rnd.sample(allinst, min(n, len(allinst)))
    worst = [(rid, j) for s, rid, j in sorted(scores, key=lambda t: (-t[0], t[1], t[2])) if (rid, j) not in pick_r][:n]
    tiles = []
    for tag, items in (("R", pick_r), ("W", worst)):
        for rid, j in items:
            rec = json.loads(recs[rid].read_text())
            im = open_image(image_root, rec)
            if im is None:
                continue
            tiles.append(draw_tile(im, rec, rec["instances"][j], tag=tag))
    if not tiles:
        return None
    tw, th = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * tw, rows * th + 16), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tw, (i // cols) * th + 16))
    ImageDraw.Draw(sheet).text((4, 2), f"{Path(label_dir).name}: R = 24 random, W = 24 worst (score: flags + |log ratio/PFERD|). "
                               "red = left, blue = right, yellow = midline; filled = v2, ring = v1", fill=(255, 255, 255))
    q = 85
    while True:
        sheet.save(out_path, quality=q)
        if Path(out_path).stat().st_size < 1_900_000 or q < 40:
            break
        q -= 10
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--reference", required=True, help="pferd_reference.json")
    ap.add_argument("--noctalo-labels", default=None, help="NOCTALO synthetic labels dir (k2/truth_sample or v11m)")
    ap.add_argument("--report", required=True)
    ap.add_argument("--sheet", action="append", default=[], help="SOURCE=IMAGE_ROOT (dir or mu2020 zip)")
    ap.add_argument("--sheet-dir", default=".")
    a = ap.parse_args(argv)
    noct = load_noctalo_labels(a.noctalo_labels) if a.noctalo_labels else None
    rep, scores = validate(a.labels, json.loads(Path(a.reference).read_text()), noct)
    sheets = {}
    by_src = {Path(d).name: d for d in a.labels}
    for s in a.sheet:
        src, root = s.split("=", 1)
        d = by_src.get(src)
        key = json.loads(next((Path(d) / "truth_ext").glob("*.json")).read_text())["source"]
        out = Path(a.sheet_dir) / f"qa_{src}.jpg"
        sheets[src] = make_sheet(d, root, scores[key], out) and str(out)
    rep["sheets"] = sheets
    Path(a.report).write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    r = main()
    for s, v in r["sources"].items():
        print(s, v["instances"], v["instance_flags"], v["lr_eye_facing"], v["lr_eye_limb_visibility"])
        for n, m in v["bone_ratios"].items():
            print("   ", n, round(m["median"], 3), m["n"], m["ref_pferd"] and round(m["ref_pferd"], 3),
                  m["rel_diff_vs_pferd"] is not None and round(m["rel_diff_vs_pferd"], 3), m["flag_gt_25pct"])
    sys.exit(0)
