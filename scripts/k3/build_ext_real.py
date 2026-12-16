"""K3 step 3.2: external real horse data -> datasets/ext_real_v1 (labels for S15 / S22 / S29 / S37 + schema masks).

Sources (data/external, see INDEX.md): APTv2 (horse = cat 3, with images), AP-10K (YOLO re-pack, horse class), Animal-Pose
(+ VOC2012 and self-collected images), Horse-30 (near side = horse's RIGHT, corrected map). Not used: Mu 2020 (synthetic,
never "real"), AwA-Pose (its head points need an overlay check on AwA2 images, which are not on this Mac), VarenPoser.

Per source the D1 converters (scripts/convert_external) write their 22-point output (labels/, masks/, truth_ext/,
provenance) to datasets/ext_real_v1/sources/<source>/ (input of scripts/validate_external). From truth_ext (raw source
points + box) this script maps every instance to the 37-point master set S37 (maps for 0-21 = keypoint_maps_external.json,
extra points = configs/schema_candidates.json per_source_maps; Horse-30 extras mirrored to the right side), then writes
  images/<split>/<id>.<ext>                hard links to data/external (gitignored, private research use only)
  labels_S{15,22,29,37}/<split>/<id>.txt   stock YOLO-pose lines; a point the source does not define -> 0 0 0
  masks_S{15,22,29,37}/<split>/<id>.txt    one line per label line: K ints, 1 = the source defines the point
  data_S{15,22,29,37}.yaml                 kpt_shape, flip_idx, kpt_names; NOTE: train with the masked loss (scripts/k3/masked_pose.py)
  instances.jsonl                          every instance (incl. dropped ones) with S37 points, masks, flags, ids
  manifest.csv, split_summary.json, aptv2_nonhorse_video_boxes.csv, provenance.json
Splits: APTv2 = its own train/val/test (disjoint by video, checked); AP-10K = its train/val; Horse-30 = by horse folder
(fixed seed, 22/4/4 + the 2 two-horse folders in train); Animal-Pose has no horse/video id -> by image (hash), the only
split that may leak a horse across splits (documented).
Defaults (variants B-E): Horse-30 near = right; of the 90 APTv2 category-3 boxes in non-horse videos the 60 that are not
horses (wildebeest, deer, 1 unclear) are dropped with their images (so the animal is not taught as background either); the
30 in the 'wolf' videos are a real horse and are kept. Variant F (old Horse-30 map) and G (all 90 boxes kept) are built from
instances.jsonl by scripts/k3/build_views.py.

  python -I scripts/k3/build_ext_real.py [--out datasets/ext_real_v1]
"""
import argparse, csv, hashlib, json, os, random, shutil, sys, subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from convert_external import aptv2, ap10k_yolo, animal_pose, horse30  # noqa: E402
from convert_external.common import (LICENCES, Writer, bbox_from_kpts, clip_bbox, get_scheme, load_maps,  # noqa: E402
                                     CONVERTER_VERSION)

EXT = ROOT / "data/external"
SC = json.loads((ROOT / "configs/schema_candidates.json").read_text())
S37 = SC["sets"]["S37_master"]["names"]
SETS = {"S15": SC["sets"]["S15_annotation"], "S22": SC["sets"]["S22_current"], "S29": SC["sets"]["S29_training"],
        "S37": SC["sets"]["S37_master"]}
H30_EXTRA_RIGHT = {"r_tuber_coxae": "Hip", "r_ischium": "Ischium", "r_elbow": "Elbow", "r_front_fetlock": "Nearfrontfetlock",
                   "l_front_fetlock": "Offfrontfetlock", "r_hind_fetlock": "Nearhindfetlock", "l_hind_fetlock": "Offhindfetlock"}
FLIP37 = SETS["S37"]["flip_idx"]
# What the 90 APTv2 category-3 boxes in non-horse videos really show (checked on crops, qa/qa_aptv2_nonhorse_video_boxes.jpg,
# 2026-12-16): the 30 'wolf'-folder boxes (2 clips of video28) are a real white horse in a rug -> kept by default;
# 'cheetah' = a wildebeest (44), 'deer' = deer (15), 'cat' = an unclear dark animal (1) -> dropped by default (60 boxes).
NONHORSE_SPECIES = {"wolf": "horse", "cheetah": "wildebeest", "deer": "deer", "cat": "unclear"}


def mirror_name(n):
    return "r_" + n[2:] if n.startswith("l_") else "l_" + n[2:] if n.startswith("r_") else n


def extra_map(scheme_key):
    """S37 extra point -> (source name, quality)."""
    if scheme_key in ("ap10k", "aptv2"):
        src = SC["per_source_maps"]["ap10k_aptv2"]
    elif scheme_key == "animal_pose":
        src = SC["per_source_maps"]["animal_pose"]
    elif scheme_key == "horse30_nearright":
        return {k: (v, "exact (near side = right)") for k, v in H30_EXTRA_RIGHT.items()}
    elif scheme_key == "horse30_nearleft_old":
        return {mirror_name(k): (v, "OLD map near = left (variant F only)") for k, v in H30_EXTRA_RIGHT.items()}
    else:
        raise KeyError(scheme_key)
    out = {}
    for n in S37[22:]:
        v = src.get(n)
        if v is None: continue
        out[n] = (v[0], v[1].split(":")[0]) if isinstance(v, list) else (v, "exact")
    return out


def s37_map(maps, scheme_key):
    """S37 index -> source index (None = not defined), plus quality per S37 point."""
    sch = get_scheme(maps, scheme_key); names = sch["source"]
    m = [None] * 37; q = ["none"] * 37
    for i in range(22):
        s = sch["map"].get(str(i))
        if s is not None:
            m[i] = s; q[i] = (sch.get("quality", {}).get(str(i)) or "exact").split(" ")[0]
    for n, (srcname, qual) in extra_map(scheme_key).items():
        assert srcname in names, f"{scheme_key}: {srcname} not in source names {names}"
        m[S37.index(n)] = names.index(srcname); q[S37.index(n)] = qual
    return m, q


def map_inst(src_xyv, m, W, H):
    kp, mask, oob = [], [], 0
    for i in range(37):
        s = m[i]
        if s is None: kp.append([0.0, 0.0, 0]); mask.append(0); continue
        mask.append(1)
        x, y, v = src_xyv[s]
        if v <= 0 or x is None or y is None: kp.append([0.0, 0.0, 0]); continue
        if not (0 <= x <= W and 0 <= y <= H): kp.append([0.0, 0.0, 0]); oob += 1; continue
        kp.append([round(float(x), 3), round(float(y), 3), int(v)])
    return kp, mask, oob


def yolo(kp, box, W, H, idx):
    x, y, w, h = box
    v = [(x + w / 2) / W, (y + h / 2) / H, w / W, h / H]
    out = ["0"] + [f"{min(max(a, 0.0), 1.0):.6f}" for a in v]
    for i in idx:
        px, py, vv = kp[i]
        out += [f"{px / W:.6f}", f"{py / H:.6f}", str(int(vv))] if vv > 0 else ["0.000000", "0.000000", "0"]
    return " ".join(out)


def h_split(key, fr=(0.8, 0.1)):
    r = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if r < fr[0] else "val" if r < fr[0] + fr[1] else "test"


def horse30_splits(folders, seed=0):
    two = sorted(f for f in folders if f.lower().startswith("two"))
    rest = sorted(f for f in folders if f not in two); rnd = random.Random(seed); rnd.shuffle(rest)
    sp = {f: "train" for f in two}
    for i, f in enumerate(rest): sp[f] = "test" if i < 4 else "val" if i < 8 else "train"
    return sp


def load_sources(maps, work):
    """Run the D1 converters (22-point output, provenance) and return {source: (records, scheme_key, image_root)}."""
    out = {}
    ann = EXT / "aptv2_annotations/unpacked/APTv2/annotations"
    out["aptv2"] = (aptv2.load(ann, (3,)), "aptv2", EXT / "aptv2/unpacked/APTv2/data")
    out["ap10k"] = (ap10k_yolo.load(EXT / "ap10k_yolo/unpacked/ap10k-pose"), "ap10k", EXT / "ap10k_yolo/unpacked/ap10k-pose")
    voc = EXT / "voc2012/unpacked/VOCdevkit/VOC2012/JPEGImages"; selfc = EXT / "animal_pose/unpacked/animalpose_image_part2"
    out["animal_pose"] = (animal_pose.load(EXT / "animal_pose/keypoints.json", [voc, selfc]), "animal_pose", None)
    out["horse30"] = (horse30.load(EXT / "horse30/unpacked/horse10", maps, scheme="horse30_nearright"), "horse30_nearright",
                      EXT / "horse30/unpacked/horse10/labeled-data")
    for src, (recs, key, _r) in out.items():
        w = Writer(work / src, src, key, maps, LICENCES[src]).convert(recs)
        w.finish({}, {"written_by": "scripts/k3/build_ext_real.py (D1 converters, 22-point output for validate_external)"})
    return out


def image_path(src, rec, root):
    if src == "aptv2": return root / rec.source_image
    if src == "ap10k": return root / rec.source_image
    if src == "horse30": return root / rec.source_image.replace("labeled-data/", "")
    if src == "animal_pose":
        return animal_pose.find_image([EXT / "voc2012/unpacked/VOCdevkit/VOC2012/JPEGImages",
                                       EXT / "animal_pose/unpacked/animalpose_image_part2"], rec.source_image)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "datasets/ext_real_v1"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    maps = load_maps()
    srcs = load_sources(maps, out / "sources")
    mp = {k: s37_map(maps, k) for k in ("aptv2", "ap10k", "animal_pose", "horse30_nearright", "horse30_nearleft_old")}
    h30_split = horse30_splits({r.horse_id for r in srcs["horse30"][0]})
    rows, inst_rows, nonhorse, quality = [], [], [], {}
    st = Counter()
    for src, (recs, key, root) in srcs.items():
        m, q = mp[key]; quality[src] = dict(zip(S37, q))
        for r in sorted(recs, key=lambda r: r.id):
            ip = image_path(src, r, root)
            if r.img_w is None or ip is None or not Path(ip).exists(): st[f"{src}:no_image"] += 1; continue
            W, H = r.img_w, r.img_h
            split = {"aptv2": r.split_hint, "ap10k": r.split_hint}.get(src) or (h30_split[r.horse_id] if src == "horse30" else h_split(r.id))
            insts = []
            for j, ins in enumerate(r.instances):
                box = ins.bbox
                if box is None: box = bbox_from_kpts([tuple(p) for p in ins.src_kpts], W, H)
                else: box = clip_bbox(box, W, H)
                if box is None or box[2] <= 0 or box[3] <= 0: st[f"{src}:skipped_no_bbox"] += 1; continue
                kp, mask, oob = map_inst(ins.src_kpts, m, W, H)
                d = dict(image=r.id, j=j, source=src, split=split, box=[round(b, 3) for b in box], kp37=kp, mask37=mask, oob=oob,
                         track_id=ins.track_id, source_ann_id=ins.source_ann_id, horse_id=r.horse_id, video_id=r.video_id,
                         nonhorse_video=bool(src == "aptv2" and not ins.extra.get("category_matches_folder", True)))
                d["shows"] = NONHORSE_SPECIES.get(ins.extra.get("folder_species"), "?") if d["nonhorse_video"] else "horse"
                d["drop_default"] = d["shows"] != "horse"
                if src == "horse30":
                    kpo, masko, _ = map_inst(ins.src_kpts, mp["horse30_nearleft_old"][0], W, H); d.update(kp37_old=kpo, mask37_old=masko)
                if d["nonhorse_video"]:
                    nonhorse.append(dict(image=r.id, split=split, source_image=r.source_image, folder=ins.extra.get("folder_species"), shows=d["shows"],
                                         dropped_by_default=int(d["drop_default"]),
                                         ann_id=ins.source_ann_id, video_id=r.video_id, box=d["box"]))
                insts.append(d)
            if not insts: continue
            drop_img = all(i["drop_default"] for i in insts)
            ext = Path(ip).suffix.lower()
            rows.append(dict(id=r.id, source=src, split=split, w=W, h=H, file=f"images/{split}/{r.id}{ext}", source_image=str(Path(ip).relative_to(EXT)),
                             horse_id=r.horse_id, video_id=r.video_id, n_inst=len(insts), default_use=int(not drop_img),
                             n_nonhorse_video=sum(i["nonhorse_video"] for i in insts), n_dropped_default=sum(i["drop_default"] for i in insts)))
            inst_rows += insts
            dst = out / "images" / split / f"{r.id}{ext}"; dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(ip, dst)
    # labels per set (default variant: drop the non-horse-video boxes and their images)
    byimg = defaultdict(list)
    for i in inst_rows: byimg[i["image"]].append(i)
    for r in rows:
        if not r["default_use"]: continue
        ins = [i for i in byimg[r["id"]] if not i["drop_default"]]
        for sname, sset in SETS.items():
            idx = sset["index_in_master"]
            for sub, lines in ((f"labels_{sname}", [yolo(i["kp37"], i["box"], r["w"], r["h"], idx) for i in ins]),
                               (f"masks_{sname}", [" ".join(str(i["mask37"][k]) for k in idx) for i in ins])):
                p = out / sub / r["split"] / f"{r['id']}.txt"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("\n".join(lines) + "\n")
    with open(out / "instances.jsonl", "w") as f:
        for i in inst_rows: f.write(json.dumps(i, separators=(",", ":")) + "\n")
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(out / "aptv2_nonhorse_video_boxes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(nonhorse[0])); w.writeheader(); w.writerows(nonhorse)
    for sname, sset in SETS.items():
        y = [f"# ext_real_v1 {sname} ({sset['n']} points): external REAL horse labels (APTv2, AP-10K, Animal-Pose, Horse-30 near=right).",
             "# Points a source does not define are 0 0 0 here AND 0 in masks_" + sname + "/: train only with the masked loss",
             "# (scripts/k3/masked_pose.py); stock Ultralytics would teach them as 'not visible'.",
             f"path: {out}", "train: images/train", "val: images/val", "test: images/test",
             f"kpt_shape: [{sset['n']}, 3]", "flip_idx: [" + ", ".join(map(str, sset["flip_idx"])) + "]",
             "names:", "  0: horse", "kpt_names: [" + ", ".join(sset["names"]) + "]", f"labels_dir: labels_{sname}", f"schema_mask_dir: masks_{sname}"]
        (out / f"data_{sname}.yaml").write_text("\n".join(y) + "\n")
    # summary
    summ = {"images": Counter(), "instances": Counter(), "points_defined": {}, "visible_per_point": {}}
    for r in rows:
        if r["default_use"]: summ["images"][f"{r['source']}/{r['split']}"] += 1
    for i in inst_rows:
        if i["drop_default"]: continue
        summ["instances"][f"{i['source']}/{i['split']}"] += 1
        for k, n in enumerate(S37):
            summ["visible_per_point"].setdefault(n, Counter())[i["source"]] += int(i["kp37"][k][2] > 0)
            summ["points_defined"].setdefault(n, Counter())[i["source"]] += i["mask37"][k]
    summ = {k: (dict(v) if isinstance(v, Counter) else {kk: dict(vv) for kk, vv in v.items()}) for k, v in summ.items()}
    summ.update(skipped=dict(st), nonhorse_video_boxes=len(nonhorse), nonhorse_video_shows=dict(Counter(x["shows"] for x in nonhorse)),
                dropped_default_boxes=sum(x["dropped_by_default"] for x in nonhorse), dropped_default_images=sum(1 for r in rows if not r["default_use"]),
                quality=quality, horse30_split=h30_split)
    (out / "split_summary.json").write_text(json.dumps(summ, indent=1))
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "provenance.json").write_text(json.dumps(dict(builder="scripts/k3/build_ext_real.py", repo_commit=git, converter=CONVERTER_VERSION,
                                                         keypoint_maps=maps["_path"], keypoint_maps_sha256=maps["_sha256"],
                                                         maps_extra_sha256=maps.get("_extra_sha256"), schema="configs/schema_candidates.json",
                                                         licences={s: LICENCES[s] for s in srcs}), indent=1))
    print(json.dumps({k: summ[k] for k in ("images", "instances", "skipped", "nonhorse_video_boxes", "nonhorse_video_shows", "dropped_default_boxes", "dropped_default_images")}, indent=1))


if __name__ == "__main__":
    main()
