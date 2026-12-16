"""K3 step 3.1 (output): per-set labels for noctalo22_v11m2 next to its images.

Input: datasets/noctalo22_v11m2/labels/<split>/*.txt (S22, as trained in pose_v11m2) + out/k3_repose/chunk_*/truth37/*.json
(re-posed S37 extras; run repose_s37.py run + check first: this script refuses to run unless check_s22.json passed).
Output (in datasets/noctalo22_v11m2/):
  labels_S15/ labels_S22/ labels_S29/ labels_S37/ <split>/<frame>.txt   box = stored box; points 0-21 = the stored S22 values
                                                                        (byte-identical); extras from truth37
  truth37/<frame>.json                                                  copy of the re-pose output (true px, reasons)
  views/S{15,22,29,37}/{images -> ../../images, labels -> ../../labels_S*}   so stock Ultralytics finds the labels
  data_S{15,22,29,37}.yaml                                              kpt_shape, flip_idx, kpt_names from configs/schema_candidates.json
Synthetic labels define every point: no schema mask needed (all 1).
  python scripts/k3/write_synth_sets.py
"""
import glob, json, os, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "datasets/noctalo22_v11m2"
SC = json.loads((ROOT / "configs/schema_candidates.json").read_text())
SETS = {"S15": SC["sets"]["S15_annotation"], "S22": SC["sets"]["S22_current"], "S29": SC["sets"]["S29_training"], "S37": SC["sets"]["S37_master"]}
SPLITS = ("train", "val_iid", "val_ood")


def main():
    chk = json.loads((ROOT / "out/k3_repose/check_s22.json").read_text())["summary"]
    assert chk["passed"], f"S22 re-projection check did not pass: {chk}"
    tr = {Path(p).stem: Path(p) for p in glob.glob(str(ROOT / "out/k3_repose/chunk_*/truth37/*.json"))}
    names37 = SETS["S37"]["names"]
    for s in SETS:
        for d in (DS / f"labels_{s}", DS / "views" / s):
            if d.exists(): shutil.rmtree(d)
    (DS / "truth37").mkdir(exist_ok=True)
    n = {s: 0 for s in SPLITS}; vis = {k: [0, 0, 0] for k in names37[22:]}
    for split in SPLITS:
        for f in sorted((DS / "labels" / split).glob("*.txt")):
            p = f.read_text().split(); assert len(p) == 5 + 66, f
            t = json.loads(tr[f.stem].read_text()); W, H = t["size"]
            assert [q["name"] for q in t["extra"]] == names37[22:]
            pts = [p[5 + 3 * i: 8 + 3 * i] for i in range(22)]
            for q in t["extra"]:
                pts.append([f"{q['x'] / W:.6f}", f"{q['y'] / H:.6f}", str(q["v"])] if q["v"] > 0 else ["0.000000", "0.000000", "0"])
                vis[q["name"]][q["v"]] += 1
            for s, st in SETS.items():
                o = DS / f"labels_{s}" / split / f.name; o.parent.mkdir(parents=True, exist_ok=True)
                o.write_text(" ".join(p[:5] + [x for i in st["index_in_master"] for x in pts[i]]) + "\n")
            shutil.copyfile(tr[f.stem], DS / "truth37" / f"{f.stem}.json"); n[split] += 1
    for s, st in SETS.items():
        v = DS / "views" / s; v.mkdir(parents=True)
        os.symlink("../../images", v / "images"); os.symlink(f"../../labels_{s}", v / "labels")
        y = [f"# NOCTALO v0.11m2 synthetic, keypoint set {s} ({st['n']} points; K3). Labels: labels_{s}/ (via views/{s}/labels).",
             "# Points 0-21 of S22/S29/S37 = the original v11m2 labels; extras re-posed from the saved plans (scripts/k3/repose_s37.py).",
             f"path: {v}", "train: images/train", "val: images/val_iid", "val_ood: images/val_ood   # not an Ultralytics key",
             "names:", "  0: horse", f"kpt_shape: [{st['n']}, 3]", "flip_idx: [" + ", ".join(map(str, st["flip_idx"])) + "]",
             "kpt_names: [" + ", ".join(st["names"]) + "]"]
        (DS / f"data_{s}.yaml").write_text("\n".join(y) + "\n")
    json.dump(dict(frames=n, extra_visibility_v0_v1_v2=vis), open(DS / "k3_sets_summary.json", "w"), indent=1)
    print(n); print({k: v for k, v in vis.items()})


if __name__ == "__main__":
    main()
