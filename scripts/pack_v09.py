"""Package gen.py output folders of a --profile cctv plan into one YOLO-pose dataset split by the plan's `split` field (train / val_iid / val_ood).
python scripts/pack_v09.py <dst> <gen_out_dir> [<gen_out_dir> ...]
Copies images (zone-masked, what the model sees), labels and truth json, merges the meta files into meta.json, copies every env_*.json /
env_*.diff into provenance/, writes data.yaml (val = val_iid, val_ood listed as an extra key) and split_summary.json
(frames per split x behaviour, IR share, lens). Generator commit: provenance/ (all chunks must share one git_sha; a warning otherwise)."""
import sys, os, glob, json, shutil, collections
dst, srcs = sys.argv[1], sys.argv[2:]
SPLITS = ("train", "val_iid", "val_ood")
for s in SPLITS:
    for d in ("images", "labels", "truth"): os.makedirs(f"{dst}/{d}/{s}", exist_ok=True)
os.makedirs(f"{dst}/provenance", exist_ok=True)
meta = []; shas = set()
for src in srcs:
    tag = os.path.basename(os.path.normpath(src))
    for e in glob.glob(f"{src}/env_*"):
        shutil.copy(e, f"{dst}/provenance/{tag}_{os.path.basename(e)}")
        if e.endswith(".json"): shas.add(json.load(open(e)).get("git_sha"))
    for mf in glob.glob(f"{src}/meta_*.json"):
        for m in json.load(open(mf)):
            n, s = m["image"], m.get("split", "train")
            if not os.path.exists(f"{src}/images/train/{n}.jpg"): continue
            shutil.copy(f"{src}/images/train/{n}.jpg", f"{dst}/images/{s}/{n}.jpg"); shutil.copy(f"{src}/labels/train/{n}.txt", f"{dst}/labels/{s}/{n}.txt")
            if os.path.exists(f"{src}/truth/{n}.json"): shutil.copy(f"{src}/truth/{n}.json", f"{dst}/truth/{s}/{n}.json")
            meta.append(dict(m, source=tag))
if len(shas) > 1: print("WARNING: chunks from different generator commits:", shas)
json.dump(meta, open(f"{dst}/meta.json", "w"), indent=1)
C = collections.Counter
summ = {s: dict(n=sum(1 for m in meta if m.get("split", "train") == s), behaviour=C(m.get("behaviour") for m in meta if m.get("split", "train") == s),
                ir=round(sum(1 for m in meta if m.get("split", "train") == s and m["scene"]["light"].get("mode") == "ir") / max(1, sum(1 for m in meta if m.get("split", "train") == s)), 3),
                lens=C(m["camera"].get("lens") for m in meta if m.get("split", "train") == s)) for s in SPLITS}
json.dump(dict(git_sha=sorted(x for x in shas if x), splits=summ), open(f"{dst}/split_summary.json", "w"), indent=1, default=dict)
y = open("configs/noctalo22-pose.yaml").read()
y = y.split("names:", 1)[1]
open(f"{dst}/data.yaml", "w").write(f"# NOCTALO-22 v0.9 CCTV profile, packed by scripts/pack_v09.py; generator commit(s): {', '.join(sorted(x for x in shas if x))}\n"
                                    f"path: {os.path.abspath(dst)}\ntrain: images/train\nval: images/val_iid\nval_ood: images/val_ood   # held-out stalls / lights / coats (not an Ultralytics key: evaluate separately)\n\nnames:" + y)
print(json.dumps(summ, indent=1, default=dict))
