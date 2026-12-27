"""Builds real/anno26/_dataset (Ultralytics pose, 26 points). Three sources:
  synthetic v12 clips with exact 3D labels (repose26.py), external real horses with a subset of points (ext_real_v1),
  and the approved real frames (repeated, so a few of them are not drowned)."""
import json, os, random, shutil
from common import *

EXT_N, REPEAT = 1000, 12

def line(box, W, H, pts):
    x0, y0, x1, y1 = box
    s = f"0 {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}"
    for x, y, v in pts:
        s += f" {min(max(x/W,0),1):.6f} {min(max(y/H,0),1):.6f} {v}" if v in (1, 2) else f" 0 0 {v}"
    return s

def build():
    if DATA.exists(): shutil.rmtree(DATA)
    for d in ("images", "labels"): (DATA / d).mkdir(parents=True)
    train, val = [], []
    def put(name, src, lines, to, times=1):
        dst = DATA / "images" / f"{name}.jpg"
        if isinstance(src, Image.Image): src.save(dst, quality=95)
        else: os.symlink(src, dst)
        (DATA / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n"); to += [str(dst)] * times
    # synthetic
    v12 = ROOT / "datasets/noctalo22_v12"; n_syn = 0
    for t in sorted((ROOT / "out/anno26_synth").glob("chunk_*/truth37/*.json")):
        j = json.loads(t.read_text()); name = j["image"]
        lab = next(v12.glob(f"labels/*/{name}.txt"), None)
        if lab is None: continue
        W, H = j["size"]; f = [float(a) for a in lab.read_text().split()]
        box = ((f[1]-f[3]/2)*W, (f[2]-f[4]/2)*H, (f[1]+f[3]/2)*W, (f[2]+f[4]/2)*H)
        P = {p["name"]: (p["x"], p["y"], p["v"]) for p in j["points22"] + j["extra"]}
        P = {OLD.get(k, k) if k == "neck" else k: v for k, v in P.items()}
        for new in ("l_front", "r_front", "l_hind", "r_hind"): P.setdefault(new + "_toe", (0, 0, MASKED))
        split = lab.parent.name
        put("syn_" + name, v12 / "images" / split / f"{name}.jpg", [line(box, W, H, [P[n] for n in NAMES])], train if split == "train" else val); n_syn += 1
    # external real: only the points whose definition matches
    ext = ROOT / "datasets/ext_real_v1"
    old29 = next((ROOT / "datasets/ext_real_v1").glob("data_S29.yaml")).read_text()
    src = [s.strip() for s in old29.split("kpt_names: [")[1].split("]")[0].split(",")]
    imgs = sorted((ext / "images/train").iterdir()); random.Random(26).shuffle(imgs); n_ext = 0
    for im in imgs[:EXT_N]:
        lab = ext / "labels_S29/train" / f"{im.stem}.txt"; mask = ext / "masks_S29/train" / f"{im.stem}.txt"
        if not (lab.exists() and mask.exists()): continue
        out = []
        for l, m in zip(lab.read_text().splitlines(), mask.read_text().splitlines()):
            f = l.split(); m = m.split(); kp = f[5:]; pts = []
            for n in NAMES:
                o = "neck" if n == "poll" else n
                if o in src and m[src.index(o)] == "1":
                    i = src.index(o) * 3; pts.append((float(kp[i]), float(kp[i+1]), int(float(kp[i+2]))))
                else: pts.append((0, 0, MASKED))
            cx, cy, w, h = map(float, f[1:5])
            out.append(line((cx-w/2, cy-h/2, cx+w/2, cy+h/2), 1, 1, pts))
        if out: put("ext_" + im.stem, im.resolve(), out, train); n_ext += 1
    # approved real frames
    n_real = 0
    for batch, name, c in approved():
        if held_out(name): continue
        im = zone_image(ANNO / batch / "images" / f"{name}.jpg", name); W, H = im.size
        pl = [p for p in c["points"] if p[2]]
        xs, ys = [p[0] for p in pl], [p[1] for p in pl]; m = 0.06 * max(max(xs)-min(xs), max(ys)-min(ys))
        box = (max(min(xs)-m, 0), max(min(ys)-m, 0), min(max(xs)+m, W), min(max(ys)+m, H))
        put("real_" + name, im, [line(box, W, H, [(p[0], p[1], p[2] or MASKED) for p in c["points"]])], train, REPEAT); n_real += 1
    (DATA / "train.txt").write_text("\n".join(train) + "\n"); (DATA / "val.txt").write_text("\n".join(val or train[:50]) + "\n")
    (DATA / "data.yaml").write_text(f"path: {DATA}\ntrain: train.txt\nval: val.txt\nnames:\n  0: horse\nkpt_shape: [26, 3]\nflip_idx: {FLIP}\nkpt_names:\n  0: {NAMES}\n")
    info = dict(synthetic=n_syn, external=n_ext, approved_real=n_real); print("dataset", info); return info

if __name__ == "__main__":
    build()
