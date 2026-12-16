"""Shared helpers for external -> NOCTALO-22 converters (labels only).

Target layout (see research/09_agent_plan.md section 4):
  <out>/labels/<split>/<id>.txt      YOLO-pose, class 0, 5 + 22*3 = 71 numbers per line, normalised, 6 decimals
  <out>/masks/<split>/<id>.txt       one line per instance: 22 ints, 1 = point defined by the source schema
  <out>/truth_ext/<id>.json          full record (source names, mapped px coords, schema_mask, quality, ids)
  <out>/manifest.csv                 id, source, split_hint, horse_id, video_id, n_inst, n_schema, n_visible ...
  <out>/data.yaml                    kpt_shape [22, 3], flip_idx, names, sigma-file reference
  <out>/provenance/provenance.json   converter version/sha, keypoint_maps.json sha256, source archive sha256

Rules (common to all sources):
  * point absent from the source schema   -> x=y=0, v=0, schema_mask=0
  * point in schema but unlabeled          -> x=y=0, v=0, schema_mask=1
  * labelled & visible                     -> v=2; labelled & occluded (only if the source says so) -> v=1
  * labelled but outside the image         -> v=0, schema_mask=1, counted as `oob`
  * never fill a point from a "similar" point; maps come from keypoint_maps.json (+ maps_extra.json)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
CONVERTER_VERSION = "d1-0.1"

NOCTALO22 = ["l_eye", "r_eye", "nose", "neck", "tail_base", "l_shoulder", "l_carpus", "l_front_hoof",
             "r_shoulder", "r_carpus", "r_front_hoof", "l_stifle", "l_hock", "l_hind_hoof", "r_stifle",
             "r_hock", "r_hind_hoof", "l_ear", "r_ear", "withers", "croup", "tail_tip"]
K = len(NOCTALO22)
FLIP_IDX = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13, 18, 17, 19, 20, 21]
# skeleton from noctalo-22-labelling-spec.md section 2
SKELETON = [(2, 0), (2, 1), (0, 1), (0, 17), (1, 18), (17, 3), (18, 3), (2, 3), (3, 19), (19, 20), (20, 4),
            (4, 21), (19, 5), (5, 6), (6, 7), (19, 8), (8, 9), (9, 10), (20, 11), (11, 12), (12, 13),
            (20, 14), (14, 15), (15, 16)]

_REPO_MAPS = HERE.parents[1] / "configs" / "keypoint_maps_external.json"   # repo copy (== data/external/_sources/keypoint_maps.json)
DEFAULT_MAPS = Path(os.environ.get("NOCTALO_KEYPOINT_MAPS") or (_REPO_MAPS if _REPO_MAPS.exists() else "/mnt/project-files/datasets/keypoint_maps.json"))
EXTRA_MAPS = HERE / "maps_extra.json"

LICENCES = {
    "aptv2": "Apache-2.0 (annotations; YouTube frames, image rights not granted)",
    "ap10k": "CC BY 4.0 per AP-10K README / HF card (MMPose docs say non-commercial)",
    "animal_pose": "not stated (PASCAL VOC 2012 images + self-collected); research-only",
    "horse30": "CC BY-NC-SA 4.0 (HF card) / CC BY-NC 4.0 (license.txt in archive)",
    "mu2020": "MIT (HF card); code GPL-3.0; CAD asset pack commercial",
    "awa_pose": "MIT (annotations); AwA2 image licences per image source",
}


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_maps(path: Path | str | None = None, extra: Path | str | None = EXTRA_MAPS) -> dict:
    """Load keypoint_maps.json and merge maps_extra.json (extra entries never override the original)."""
    path = Path(path or DEFAULT_MAPS)
    maps = json.loads(Path(path).read_text())
    maps["_sha256"] = sha256_file(path)
    maps["_path"] = str(path)
    if extra and Path(extra).exists():
        ex = json.loads(Path(extra).read_text())
        for k, v in ex.items():
            if k.startswith("_"):
                continue
            maps.setdefault(k, v)
        maps["_extra_sha256"] = sha256_file(extra)
    names = [n.split("(")[0] for n in maps["noctalo22"]]  # 'neck(poll)' -> 'neck'
    assert names == NOCTALO22, f"keypoint_maps.json noctalo22 order differs from converter: {names}"
    return maps


def get_scheme(maps: dict, name: str) -> dict:
    """Return the map entry for a scheme; follows `also_for` aliases (aptv2 -> ap10k)."""
    if name in maps and isinstance(maps[name], dict) and "map" in maps[name]:
        return maps[name]
    for k, v in maps.items():
        if isinstance(v, dict) and name in v.get("also_for", []):
            return v
    raise KeyError(f"no map for scheme {name}")


def quality_of(scheme: dict, i: int) -> str:
    q = scheme.get("quality", {}).get(str(i))
    if scheme["map"].get(str(i)) is None:
        return "none"
    if q is None:
        return "exact"
    return q.split(" ")[0]  # 'approx (chin, not nostrils)' -> 'approx'


@dataclass
class Instance:
    """One animal in one image. src_kpts: list of (x, y, v_noct) in source order, px; v_noct in {0,1,2}."""
    src_kpts: list
    bbox: list | None = None           # x, y, w, h in px, or None -> from keypoints
    bbox_source: str = "source"
    cls_name: str = "horse"
    track_id: object = None
    source_ann_id: object = None
    extra: dict = field(default_factory=dict)


@dataclass
class ImageRec:
    id: str
    source: str
    source_image: str
    img_w: int | None
    img_h: int | None
    split_hint: str
    horse_id: object
    video_id: object
    instances: list
    extra: dict = field(default_factory=dict)


def map_instance(scheme: dict, src_kpts, img_w=None, img_h=None):
    """Apply a map. Returns (kp22 [[x,y,v]...], schema_mask[22], quality[22], n_oob)."""
    kp = [[0.0, 0.0, 0] for _ in range(K)]
    mask = [0] * K
    qual = ["none"] * K
    oob = 0
    for i in range(K):
        s = scheme["map"].get(str(i))
        if s is None:
            continue
        mask[i] = 1
        qual[i] = quality_of(scheme, i)
        x, y, v = src_kpts[s]
        if v <= 0 or x is None or y is None:
            continue
        if img_w is not None and img_h is not None and not (0 <= x <= img_w and 0 <= y <= img_h):
            oob += 1
            continue
        kp[i] = [float(x), float(y), int(v)]
    return kp, mask, qual, oob


def bbox_from_kpts(kp, img_w=None, img_h=None, margin=0.10):
    pts = [(x, y) for x, y, v in kp if v > 0]
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    x0, x1, y0, y1 = x0 - margin * w, x1 + margin * w, y0 - margin * h, y1 + margin * h
    if img_w is not None:
        x0, x1 = max(0.0, x0), min(float(img_w), x1)
    if img_h is not None:
        y0, y1 = max(0.0, y0), min(float(img_h), y1)
    return [x0, y0, x1 - x0, y1 - y0]


def clip_bbox(b, img_w, img_h):
    x0, y0, w, h = b
    x1, y1 = x0 + w, y0 + h
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(float(img_w), x1), min(float(img_h), y1)
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


def yolo_line(kp, bbox, img_w, img_h, cls=0) -> str:
    x, y, w, h = bbox
    vals = [(x + w / 2) / img_w, (y + h / 2) / img_h, w / img_w, h / img_h]
    out = [str(cls)] + [f"{min(max(v, 0.0), 1.0):.6f}" for v in vals]
    for px, py, v in kp:
        if v > 0:
            out += [f"{px / img_w:.6f}", f"{py / img_h:.6f}", str(int(v))]
        else:
            out += ["0.000000", "0.000000", "0"]
    return " ".join(out)


def parse_yolo_line(line: str):
    p = line.split()
    assert len(p) == 5 + 3 * K, f"expected {5 + 3 * K} numbers, got {len(p)}"
    cls = int(p[0])
    box = [float(v) for v in p[1:5]]
    kp = [[float(p[5 + 3 * i]), float(p[6 + 3 * i]), int(float(p[7 + 3 * i]))] for i in range(K)]
    return cls, box, kp


def git_sha(path=HERE) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "no-git (cloud copy; sha256 of code files in provenance)"


def code_sha256() -> dict:
    return {p.name: sha256_file(p) for p in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.json"))}


class Writer:
    """Writes one source's label-only output. Deterministic: records sorted by id before writing."""

    def __init__(self, out: Path | str, source: str, scheme_name: str, maps: dict, licence: str,
                 write_txt: bool = True):
        self.out = Path(out)
        self.source = source
        self.scheme_name = scheme_name
        self.scheme = get_scheme(maps, scheme_name)
        self.maps = maps
        self.licence = licence
        self.write_txt = write_txt
        self.rows = []
        self.stats = {"images": 0, "instances": 0, "txt_written": 0, "txt_pending_no_size": 0, "oob_points": 0,
                      "bbox_from_kpts": 0, "skipped_no_bbox": 0, "box_only_instances": 0}

    def convert(self, recs: Iterable[ImageRec]):
        recs = sorted(recs, key=lambda r: r.id)
        for r in recs:
            self._write(r)
        return self

    def _write(self, r: ImageRec):
        inst_out, lines, mlines = [], [], []
        for ins in r.instances:
            kp, mask, qual, oob = map_instance(self.scheme, ins.src_kpts, r.img_w, r.img_h)
            self.stats["oob_points"] += oob
            bbox, bsrc = ins.bbox, ins.bbox_source
            if bbox is None:
                bbox = bbox_from_kpts([tuple(p) for p in ins.src_kpts], r.img_w, r.img_h)
                bsrc = "keypoints+10%"
                self.stats["bbox_from_kpts"] += 1
            elif r.img_w is not None:
                bbox = clip_bbox(bbox, r.img_w, r.img_h)
            if bbox is None or bbox[2] <= 0 or bbox[3] <= 0:
                self.stats["skipped_no_bbox"] += 1
                continue
            if sum(1 for p in kp if p[2] > 0) == 0:
                self.stats["box_only_instances"] += 1  # kept: dropping it would leave an unlabelled horse
            inst_out.append({
                "class": ins.cls_name, "track_id": ins.track_id, "source_ann_id": ins.source_ann_id,
                "bbox_xywh_px": [round(b, 3) for b in bbox], "bbox_source": bsrc,
                "keypoints_src": {"names": self.scheme.get("source", self.scheme.get("source_guess")),
                                  "xyv": [[None if a is None else round(float(a), 3) for a in p[:2]] + [int(p[2])]
                                          for p in ins.src_kpts]},
                "keypoints_px": [[round(x, 3), round(y, 3), v] for x, y, v in kp],
                "schema_mask": mask, "quality": qual, "oob_points": oob, **ins.extra})
            if r.img_w is not None:
                lines.append(yolo_line(kp, bbox, r.img_w, r.img_h))
                mlines.append(" ".join(str(m) for m in mask))
        if not inst_out:
            return
        self.stats["images"] += 1
        self.stats["instances"] += len(inst_out)
        rec = {"id": r.id, "source": self.source, "scheme": self.scheme_name, "source_image": r.source_image,
               "img_w": r.img_w, "img_h": r.img_h, "split_hint": r.split_hint, "horse_id": r.horse_id,
               "video_id": r.video_id, "licence": self.licence, "converter": CONVERTER_VERSION,
               "keypoint_maps_sha256": self.maps["_sha256"], "noctalo22": NOCTALO22,
               "instances": inst_out, **r.extra}
        (self.out / "truth_ext").mkdir(parents=True, exist_ok=True)
        (self.out / "truth_ext" / f"{r.id}.json").write_text(json.dumps(rec, separators=(",", ":")))
        if r.img_w is not None and self.write_txt:
            for sub, ls in (("labels", lines), ("masks", mlines)):
                d = self.out / sub / r.split_hint
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{r.id}.txt").write_text("\n".join(ls) + "\n")
            self.stats["txt_written"] += 1
        else:
            self.stats["txt_pending_no_size"] += 1
        self.rows.append({"id": r.id, "source": self.source, "split_hint": r.split_hint, "horse_id": r.horse_id,
                          "video_id": r.video_id, "n_inst": len(inst_out),
                          "n_schema": sum(sum(i["schema_mask"]) for i in inst_out),
                          "n_visible": sum(1 for i in inst_out for p in i["keypoints_px"] if p[2] > 0),
                          "n_v2": sum(1 for i in inst_out for p in i["keypoints_px"] if p[2] == 2),
                          "classes": "|".join(sorted({i["class"] for i in inst_out})),
                          "txt": int(r.img_w is not None and self.write_txt),
                          "source_image": r.source_image})

    def finish(self, source_archives: dict | None = None, notes: dict | None = None):
        self.out.mkdir(parents=True, exist_ok=True)
        cols = ["id", "source", "split_hint", "horse_id", "video_id", "n_inst", "n_schema", "n_visible", "n_v2",
                "classes", "txt", "source_image"]
        with open(self.out / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in sorted(self.rows, key=lambda r: r["id"]):
                w.writerow(row)
        splits = sorted({r["split_hint"] for r in self.rows})
        yaml = ["# NOCTALO-22 external labels (" + self.source + "), written by convert_external " + CONVERTER_VERSION,
                "path: .  # D3 puts images/<split>/<id>.jpg next to labels/",
                *[f"{s}: images/{s}" for s in splits],
                f"kpt_shape: [{K}, 3]",
                "flip_idx: [" + ", ".join(map(str, FLIP_IDX)) + "]",
                "names:", "  0: horse",
                "kpt_names: [" + ", ".join(NOCTALO22) + "]",
                "oks_sigmas_file: noctalo22_oks_sigmas.json  # owned by E1, not created by D1",
                "schema_mask_dir: masks  # per-instance 22-int mask; train with a masked loss (v=0 alone is not enough)"]
        (self.out / "data.yaml").write_text("\n".join(yaml) + "\n")
        prov = {"converter": CONVERTER_VERSION, "converter_git": git_sha(), "code_sha256": code_sha256(),
                "keypoint_maps": self.maps["_path"], "keypoint_maps_sha256": self.maps["_sha256"],
                "maps_extra_sha256": self.maps.get("_extra_sha256"), "scheme": self.scheme_name,
                "source": self.source, "licence": self.licence, "source_archives": source_archives or {},
                "stats": self.stats, "notes": notes or {}}
        (self.out / "provenance").mkdir(parents=True, exist_ok=True)
        (self.out / "provenance" / "provenance.json").write_text(json.dumps(prov, indent=1))
        return self.stats
