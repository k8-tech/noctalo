"""K3 steps 3.4/3.5: build the training view of one ablation variant (configs/k3/variant_<X>.yaml).

datasets/k3_views/<X>/
  images/{syn_train,syn_val,real_train,real_val,real_test}/   symlinks to the dataset images
  labels/{...}/                                               label files of the variant's keypoint set; in real_* files a point
                                                              the source does not define is written `0 0 3` (masked: see masked_pose.py)
  train.txt (syn_train + real_train), val.txt (syn_val = v11m2 val_iid), real_val.txt, real_test.txt
  data.yaml                                                   kpt_shape / flip_idx / kpt_names of the set + k3 block (counts, config)
Variant rules (from the config): set (S15/S22/S29/S37), real sources, horse30_map (nearright | nearleft_old),
aptv2_nonhorse (drop_nonhorse = default: drop the 60 non-horse boxes, keep the 30 real-horse ones | keep_all = variant G | drop_all).
Variant A (synthetic only) has no view: it reuses pose_v11m2.
  python scripts/k3/build_views.py configs/k3/variant_B.yaml [...]
"""
import csv, json, os, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import yaml
    _yload = yaml.safe_load
except ModuleNotFoundError:   # the training venv has no PyYAML: Ultralytics' own reader parses these configs
    from ultralytics.utils import YAML as _Y
    def _yload(text): return _Y(text).parse() or {}

ROOT = Path(__file__).resolve().parents[2]
SC = json.loads((ROOT / "configs/schema_candidates.json").read_text())
_COMMON = ROOT / "configs/schema_common.json"          # K3-H common set (scripts/k3/common_points.py)
if _COMMON.exists():
    SC["sets"].update(json.loads(_COMMON.read_text())["sets"])
SETKEY = {"S15": "S15_annotation", "S22": "S22_current", "S29": "S29_training", "S37": "S37_master", "C": "C11_common"}


def load_cfg(p):
    c = _yload(Path(p).read_text()); c["_path"] = str(p); return c


def real_lines(inst, w, h, idx, use_old):
    kp = inst["kp37_old"] if use_old and "kp37_old" in inst else inst["kp37"]
    mk = inst["mask37_old"] if use_old and "mask37_old" in inst else inst["mask37"]
    x, y, bw, bh = inst["box"]
    out = ["0"] + [f"{min(max(v, 0.0), 1.0):.6f}" for v in ((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h)]
    nmask = 0
    for i in idx:
        if not mk[i]: out += ["0.000000", "0.000000", "3"]; nmask += 1
        elif kp[i][2] > 0: out += [f"{kp[i][0] / w:.6f}", f"{kp[i][1] / h:.6f}", str(int(kp[i][2]))]
        else: out += ["0.000000", "0.000000", "0"]
    return " ".join(out), nmask


def build(cfg):
    X = cfg["variant"]; st = SC["sets"][SETKEY[cfg["set"]]]; idx = st["index_in_master"]
    syn = ROOT / cfg["synthetic"]["dataset"]; real = ROOT / cfg["real"]["dataset"]
    out = ROOT / "datasets/k3_views" / X
    if out.exists(): shutil.rmtree(out)
    lists = defaultdict(list); stats = Counter(); masked_pts = Counter()
    # synthetic (syn_train only when the variant trains on synthetic data; syn_val always: checkpoint selection / eval)
    ldir = syn / f"labels_{cfg['set']}"
    project = not ldir.exists()                          # e.g. set C: project the S37 labels onto the set's points
    if project: ldir = syn / "labels_S37"
    use_syn = cfg["synthetic"].get("train", True)
    for sub, split in (("syn_train", "train"), ("syn_val", "val_iid")):
        if sub == "syn_train" and not use_syn: continue
        for f in sorted((ldir / split).glob("*.txt")):
            im = syn / "images" / split / f"{f.stem}.jpg"
            di = out / "images" / sub / im.name; dl = out / "labels" / sub / f.name
            di.parent.mkdir(parents=True, exist_ok=True); dl.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(im, di); lists[sub].append(str(di)); stats[sub] += 1
            if not project: shutil.copyfile(f, dl); continue
            rows = []
            for line in f.read_text().split("\n"):
                t = line.split()
                if not t: continue
                assert len(t) == 5 + 37 * 3, (f, len(t))
                rows.append(" ".join(t[:5] + [x for i in idx for x in t[5 + 3 * i:8 + 3 * i]]))
            dl.write_text("\n".join(rows) + "\n")
    # real
    man = {r["id"]: r for r in csv.DictReader(open(real / "manifest.csv"))}
    byimg = defaultdict(list)
    for line in open(real / "instances.jsonl"):
        i = json.loads(line); byimg[i["image"]].append(i)
    rc = cfg["real"]; srcs = set(rc["sources"]); mode = rc.get("aptv2_nonhorse", "drop_nonhorse"); use_old = rc.get("horse30_map") == "nearleft_old"
    for iid, r in sorted(man.items()):
        if r["source"] not in srcs: continue
        ins = byimg[iid]
        if mode == "drop_nonhorse": ins = [i for i in ins if not i["drop_default"]]
        elif mode == "drop_all": ins = [i for i in ins if not i["nonhorse_video"]]
        elif mode != "keep_all": raise ValueError(mode)
        if not ins: stats["real_images_dropped"] += 1; continue
        sub = f"real_{r['split']}"; w, h = int(r["w"]), int(r["h"])
        src_img = real / r["file"]; di = out / "images" / sub / src_img.name; dl = out / "labels" / sub / f"{iid}.txt"
        di.parent.mkdir(parents=True, exist_ok=True); dl.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src_img, di)
        lines = []
        for i in ins:
            l, nm = real_lines(i, w, h, idx, use_old and r["source"] == "horse30"); lines.append(l); masked_pts[r["source"]] += nm
            stats[f"{sub}_instances"] += 1; stats[f"{sub}_instances_{r['source']}"] += 1
        dl.write_text("\n".join(lines) + "\n"); lists[sub].append(str(di)); stats[sub] += 1; stats[f"{sub}_{r['source']}"] += 1
    (out / "train.txt").write_text("\n".join(lists["syn_train"] + lists["real_train"]) + "\n")
    (out / "val.txt").write_text("\n".join(lists["syn_val"]) + "\n")
    (out / "syn_val.txt").write_text("\n".join(lists["syn_val"]) + "\n")
    val_key = cfg["train"].get("val_split", "val")       # H_real: real_val (no synthetic image in the run at all)
    for s in ("real_val", "real_test"): (out / f"{s}.txt").write_text("\n".join(lists[s]) + "\n")
    meta = dict(variant=X, set=cfg["set"], config=cfg["_path"], n_syn_train=stats["syn_train"], n_real_train=stats["real_train"], val=val_key,
                labels_projected_from_S37=project,
                stats=dict(stats), masked_points_per_source=dict(masked_pts))
    y = [f"# K3 variant {X}: {cfg.get('purpose', '')}", "# built by scripts/k3/build_views.py; train ONLY with scripts/k3/train_k3.py (masked loss, 50/50 mixing)",
         f"path: {out}", "train: train.txt", f"val: {val_key}.txt", "real_val: real_val.txt   # not an Ultralytics key", "real_test: real_test.txt   # not an Ultralytics key",
         "names:", "  0: horse", f"kpt_shape: [{st['n']}, 3]", "flip_idx: [" + ", ".join(map(str, st["flip_idx"])) + "]",
         "kpt_names:", "  0: [" + ", ".join(st["names"]) + "]", "k3: " + json.dumps(meta)]
    (out / "data.yaml").write_text("\n".join(y) + "\n")
    (out / "view_summary.json").write_text(json.dumps(meta, indent=1))
    return out, meta


if __name__ == "__main__":
    for p in sys.argv[1:]:
        o, m = build(load_cfg(p)); print(o, json.dumps({k: m[k] for k in ("n_syn_train", "n_real_train")}), m["stats"].get("real_images_dropped", 0), "real images dropped")
