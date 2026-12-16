"""K3 evaluation sets in one schema-free format (GT by keypoint NAME), so every K3 model (S15 / S22 / S29 / S37 / C) is
scored by the same code on the points it shares with the GT (scripts/k3/eval_k3.py).

  .venv/bin/python scripts/k3/make_evalsets.py          # -> datasets/k3_eval/<set>.jsonl (+ mu2020_test/*.jpg)

One line per image: {"image": path relative to the repo root, "group": slice name, "instances": [{"box": [x0, y0, x1, y1],
"kp": {name: [x, y, v]}}]}; a name is present only if the source defines it (v = 0 there = defined but not labelled / out
of frame; PCK counts v > 0, as in REPORT_v11m2).
Sets:
  real_cctv      datasets/noctalo22/images/val: the 76 labelled real stall CCTV frames of REPORT_v11m2 (S22 GT; day / night / wyze)
  ext_real_test  datasets/ext_real_v1 test split (APTv2 / Animal-Pose / Horse-30; default B-F box filter), group = source
  syn_val        NOCTALO v11m2 val_iid (149 frames, S37 GT), group = day / night
  mu2020_test    1,000 Mu 2020 frames (fixed draw, seed 0) re-encoded as JPEG q95 into datasets/k3_eval/mu2020_test/,
                 GT = every point the TigDog map defines (left/right verified, research/k3_common_points.md)
  demo_walk      the three rendered v0.11m3 walk demo series (out/demo_walk_render/s70x, 180 frames, S22 GT), group = series
  wyze_clip      51 consecutive UNLABELLED real Wyze frames (real/images/val/day_wyze_*): detection rate and jitter only
"""
import csv, glob, json, os, random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SC = json.loads((ROOT / "configs/schema_candidates.json").read_text())
KM = json.loads((ROOT / "configs/keypoint_maps_external.json").read_text())
S22 = SC["sets"]["S22_current"]["names"]; S37 = SC["sets"]["S37_master"]["names"]
OUT = ROOT / "datasets/k3_eval"


def rel(p): return os.path.relpath(p, ROOT)


def yolo_gt(img, lab, names, w, h):
    ins = []
    if not os.path.exists(lab): return ins
    for line in open(lab):
        t = line.split()
        if len(t) < 5 + 3 * len(names): continue
        v = np.array(t[1:5 + 3 * len(names)], float); cx, cy, bw, bh = v[:4] * [w, h, w, h]; kp = v[4:].reshape(len(names), 3)
        ins.append(dict(box=[round(cx - bw / 2, 2), round(cy - bh / 2, 2), round(cx + bw / 2, 2), round(cy + bh / 2, 2)],
                        kp={n: [round(kp[j, 0] * w, 2), round(kp[j, 1] * h, 2), int(kp[j, 2])] for j, n in enumerate(names)}))
    return ins


def imsize(p):
    from PIL import Image
    with Image.open(p) as im: return im.size


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)} images, {sum(len(r['instances']) for r in rows)} instances")


def real_cctv():
    rows = []
    for img in sorted(glob.glob(str(ROOT / "datasets/noctalo22/images/val/*.jpg"))):
        w, h = imsize(img); ins = yolo_gt(img, img.replace("/images/", "/labels/")[:-4] + ".txt", S22, w, h)
        if not ins: continue
        b = os.path.basename(img); g = "wyze" if "wyze" in b else "night" if "night" in b else "day"
        rows.append(dict(image=rel(img), group=g, instances=ins[:1]))     # REPORT_v11m2: one horse per frame
    write("real_cctv", rows)


def ext_real_test():
    real = ROOT / "datasets/ext_real_v1"
    man = {r["id"]: r for r in csv.DictReader(open(real / "manifest.csv"))}
    by = defaultdict(list)
    for line in open(real / "instances.jsonl"):
        i = json.loads(line)
        if i["split"] == "test" and not i["drop_default"]: by[i["image"]].append(i)
    rows = []
    for iid in sorted(by):
        r = man[iid]; ins = []
        for i in by[iid]:
            x, y, bw, bh = i["box"]
            ins.append(dict(box=[x, y, x + bw, y + bh], kp={S37[k]: i["kp37"][k] for k in range(37) if i["mask37"][k]}))
        rows.append(dict(image=rel(real / r["file"]), group=r["source"], instances=ins))
    write("ext_real_test", rows)


def syn_val():
    D = ROOT / "datasets/noctalo22_v11m2"
    meta = {m["image"]: m for m in json.load(open(D / "meta.json"))} if (D / "meta.json").exists() else {}
    rows = []
    for img in sorted(glob.glob(str(D / "images/val_iid/*.jpg"))):
        w, h = imsize(img); st = Path(img).stem
        ins = yolo_gt(img, str(D / "labels_S37/val_iid" / f"{st}.txt"), S37, w, h)
        if ins: rows.append(dict(image=rel(img), group="night" if meta.get(st, {}).get("night") else "day", series=st.split("_f")[0], instances=ins))
    write("syn_val", rows)


def mu2020_test(n=1000):
    from PIL import Image
    e = KM["mu2020_tigdog18"]; src = e["source"]; vidx = e["vertex_idx"]
    m = {S37[int(k)]: v for k, v in e["map"].items() if v is not None}
    for nm, v in SC["per_source_maps"]["mu2020_tigdog18"].items():
        if nm in S37 and S37.index(nm) >= 22 and v is not None: m[nm] = src.index(v[0] if isinstance(v, list) else v)
    d = ROOT / "data/external/mu2020_synthetic_horse/unpacked/horse_combineds5r5_texture"
    files = sorted(glob.glob(str(d / "*_kpts.npy")))
    if not files: print("mu2020_test: frames not found, skipped"); return
    pick = sorted(random.Random(0).sample(files, min(n, len(files))))
    od = OUT / "mu2020_test"; od.mkdir(parents=True, exist_ok=True); rows = []
    for f in pick:
        stem = os.path.basename(f)[: -len("_kpts.npy")]
        a = np.load(f, allow_pickle=False)[vidx]
        with Image.open(d / f"{stem}_seg.png") as s:
            ys, xs = np.nonzero(np.asarray(s.convert("L")) > 127); W, H = s.size
        if not len(xs): continue
        jp = od / f"mu2020_{stem.split('_SK_')[0]}.jpg"
        if not jp.exists():
            with Image.open(d / f"{stem}_img.png") as im: im.convert("RGB").save(jp, quality=95)
        kp = {}
        for nm, j in m.items():
            x, y, vis = map(float, a[j]); inside = 0 <= x < W and 0 <= y < H
            kp[nm] = [round(x, 2), round(y, 2), (2 if vis > 0.5 else 1) if inside else 0]
        rows.append(dict(image=rel(jp), group="ori_texture" if stem.startswith("ori_") else "random_texture", source_frame=stem,
                         instances=[dict(box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], kp=kp)]))
    write("mu2020_test", rows)


def demo_walk():
    rows = []
    for img in sorted(glob.glob(str(ROOT / "out/demo_walk_render/s7*/images/*/*.jpg"))):
        w, h = imsize(img); ins = yolo_gt(img, img.replace("/images/", "/labels/")[:-4] + ".txt", S22, w, h)
        if ins: rows.append(dict(image=rel(img), group=Path(img).stem.split("_f")[0], instances=ins[:1]))
    write("demo_walk", rows)


def wyze_clip():
    rows = [dict(image=rel(i), group="wyze_clip", instances=[], unlabelled=True)
            for i in sorted(glob.glob(str(ROOT / "real/images/val/day_wyze_*.jpg")))]
    write("wyze_clip", rows)


if __name__ == "__main__":
    real_cctv(); ext_real_test(); syn_val(); mu2020_test(); demo_walk(); wyze_clip()
