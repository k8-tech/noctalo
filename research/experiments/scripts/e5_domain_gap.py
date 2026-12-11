"""E5 domain-gap statistics: synthetic (val 100 + test_sequences 109) vs real (85 labelled masked, 137 raw unmasked).
Low-level image stats are computed over non-grey pixels (grey paint (114,114,114) and the generator's grey padding excluded).
Embedding gap: ultralytics yolo11m-cls (ImageNet) penultimate embeddings of (a) full frames, (b) GT horse crops."""
import json, sys, glob, numpy as np, cv2, collections
sys.path.insert(0, "/home/user/exp"); from lib import *
OUT = "/home/user/exp/out"; FIG = "/home/user/exp/fig"; os.makedirs(FIG, exist_ok=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def valid_mask(im):
    return ~(np.abs(im.astype(int) - 114).max(2) <= 3)

def noise_sigma(g):  # Immerkaer 1996 fast noise variance estimation
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float); c = cv2.filter2D(g.astype(float), -1, k)
    H, W = g.shape; return float(np.sum(np.abs(c[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6 * (W - 2) * (H - 2)))

def blockiness(g):  # mean |horizontal diff| at 8-px column boundaries / elsewhere (1.0 = no blocking)
    d = np.abs(np.diff(g.astype(float), axis=1)); idx = np.arange(d.shape[1]); b = d[:, idx % 8 == 7].mean(); o = d[:, idx % 8 != 7].mean()
    dv = np.abs(np.diff(g.astype(float), axis=0)); idy = np.arange(dv.shape[0]); bv = dv[idy % 8 == 7].mean(); ov = dv[idy % 8 != 7].mean()
    return float((b / (o + 1e-9) + bv / (ov + 1e-9)) / 2)

def img_stats(p):
    im = cv2.imread(p); m = valid_mask(im); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lap = cv2.Laplacian(g, cv2.CV_64F); er = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return dict(brightness=float(g[m].mean()), contrast=float(g[m].std()), saturation=float(hsv[..., 1][m].mean()), lap_var=float(lap[er].var()),
                noise_sigma=noise_sigma(g), blockiness=blockiness(g), is_grey=float(hsv[..., 1][m].mean() < 12), valid_frac=float(m.mean()),
                hist=np.histogram(g[m], bins=32, range=(0, 256), density=True)[0].tolist())

sets = dict(syn_val=syn_items(), syn_seq=syn_items(seq=True), real_masked=real_items(),
            real_raw=[dict(img=p, name=os.path.basename(p), group=group_of(p), gt=None) for p in sorted(glob.glob(f"{RAW}/*.jpg"))])
R = {"image_stats": {}, "label_stats": {}}; S = {}
for sname, its in sets.items():
    st = [img_stats(it["img"]) for it in its]; S[sname] = st
    grpkeys = ["all"] + (sorted(set(it["group"] for it in its)) if sname.startswith("real") else [])
    for gk in grpkeys:
        sel = [s for s, it in zip(st, its) if gk == "all" or it["group"] == gk]
        R["image_stats"][f"{sname}:{gk}"] = dict(n=len(sel), **{k: dict(mean=round(float(np.mean([s[k] for s in sel])), 3), median=round(float(np.median([s[k] for s in sel])), 3), p10=round(float(np.percentile([s[k] for s in sel], 10)), 3), p90=round(float(np.percentile([s[k] for s in sel], 90)), 3))
                                                         for k in ("brightness", "contrast", "saturation", "lap_var", "noise_sigma", "blockiness", "is_grey", "valid_frac")})
    # label stats
    labs = [it for it in its if it["gt"] is not None]
    for gk in (["all"] + (sorted(set(it["group"] for it in labs)) if sname.startswith("real") else [])):
        L = [it for it in labs if gk == "all" or it["group"] == gk]
        if not L: continue
        A = [(it["gt"]["box"][2] - it["gt"]["box"][0]) * (it["gt"]["box"][3] - it["gt"]["box"][1]) / (it["gt"]["w"] * it["gt"]["h"]) for it in L]
        cx = [((it["gt"]["box"][0] + it["gt"]["box"][2]) / 2) / it["gt"]["w"] for it in L]; cy = [((it["gt"]["box"][1] + it["gt"]["box"][3]) / 2) / it["gt"]["h"] for it in L]
        ar = [(it["gt"]["box"][2] - it["gt"]["box"][0]) / max(it["gt"]["box"][3] - it["gt"]["box"][1], 1) for it in L]
        edge = [float(it["gt"]["box"][0] < 3 or it["gt"]["box"][1] < 3 or it["gt"]["box"][2] > it["gt"]["w"] - 3 or it["gt"]["box"][3] > it["gt"]["h"] - 3) for it in L]
        V = np.array([it["gt"]["kp"][:, 2] for it in L])
        f = lambda x: dict(mean=round(float(np.mean(x)), 3), p10=round(float(np.percentile(x, 10)), 3), p90=round(float(np.percentile(x, 90)), 3))
        R["label_stats"][f"{sname}:{gk}"] = dict(n=len(L), box_area_frac=f(A), centre_x=f(cx), centre_y=f(cy), aspect_w_over_h=f(ar), box_touches_edge=round(float(np.mean(edge)), 3),
                                                 kpt_v2_rate={k: round(float((V[:, j] == 2).mean()), 2) for j, k in enumerate(KPT)},
                                                 kpt_v1_rate={k: round(float((V[:, j] == 1).mean()), 2) for j, k in enumerate(KPT)},
                                                 mean_labelled_kpts=round(float((V > 0).sum(1).mean()), 2), mean_visible_kpts=round(float((V == 2).sum(1).mean()), 2))
# histogram figure
fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
for sname, col in (("syn_val", "C0"), ("syn_seq", "C1"), ("real_raw", "C3"), ("real_masked", "C2")):
    ax[0].plot(np.arange(32) * 8 + 4, np.mean([s["hist"] for s in S[sname]], 0), col, label=sname)
    for a, k in zip(ax[1:], ("saturation", "lap_var", "noise_sigma")):
        v = np.array([s[k] for s in S[sname]]); a.hist(np.log10(v + 1) if k == "lap_var" else v, bins=25, alpha=.45, color=col, label=sname, density=True)
ax[0].set_title("grey-level histogram (valid px)"); ax[1].set_title("mean saturation"); ax[2].set_title("log10(Laplacian var + 1)"); ax[3].set_title("noise sigma (Immerkaer)"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/e5_lowlevel_hist.png", dpi=90); plt.close()
# keypoint/box geometry figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for sname, col in (("syn_val", "C0"), ("syn_seq", "C1"), ("real_masked", "C2")):
    L = [it for it in sets[sname] if it["gt"]]
    ax[0].scatter([((it["gt"]["box"][0] + it["gt"]["box"][2]) / 2) / it["gt"]["w"] for it in L], [((it["gt"]["box"][1] + it["gt"]["box"][3]) / 2) / it["gt"]["h"] for it in L], s=10, c=col, label=sname, alpha=.6)
    ax[1].hist([(it["gt"]["box"][2] - it["gt"]["box"][0]) * (it["gt"]["box"][3] - it["gt"]["box"][1]) / (it["gt"]["w"] * it["gt"]["h"]) for it in L], bins=20, range=(0, 1), alpha=.45, color=col, label=sname, density=True)
ax[0].invert_yaxis(); ax[0].set_title("box centre (x,y rel.)"); ax[1].set_title("box area / frame area"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/e5_box_geometry.png", dpi=90); plt.close()

# ---------- embedding gap ----------
from ultralytics import YOLO
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy import linalg
C = YOLO("/home/user/exp/w/yolo11m-cls.pt")
def embed(imgs):
    out = []
    for i in range(0, len(imgs), 16): out += [e.cpu().numpy() for e in C.embed(imgs[i:i + 16], imgsz=224, device="cpu", verbose=False)]
    return np.array(out)
def crops(its):
    out = []
    for it in its:
        if it["gt"] is None: continue
        im = cv2.imread(it["img"]); b = it["gt"]["box"].astype(int); H, W = im.shape[:2]
        out.append(np.ascontiguousarray(im[max(0, b[1]):min(H, b[3]), max(0, b[0]):min(W, b[2])]))
    return out
def fd(a, b, d=32):
    p = PCA(d).fit(np.vstack([a, b])); a, b = p.transform(a), p.transform(b)
    m1, m2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False); cs = linalg.sqrtm(s1 @ s2).real
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs))
def dom_clf(a, b):
    X = np.vstack([a, b]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]; X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return round(float(cross_val_score(LogisticRegression(C=0.1, max_iter=3000), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="balanced_accuracy").mean()), 3)
rng = np.random.default_rng(0)
syn_all = sets["syn_val"] + sets["syn_seq"]
E = dict(syn_full=embed([it["img"] for it in syn_all]), real_raw_full=embed([it["img"] for it in sets["real_raw"]]), real_masked_full=embed([it["img"] for it in sets["real_masked"]]),
         syn_crop=embed(crops(syn_all)), real_crop=embed(crops(sets["real_masked"])))
real_groups_full = [it["group"] for it in sets["real_raw"]]; real_groups_crop = [it["group"] for it in sets["real_masked"] if it["gt"]]
emb = {}
perm = rng.permutation(len(E["syn_full"])); h = len(perm) // 2
emb["FD_pca32_syn_half_vs_syn_half (noise floor)"] = round(fd(E["syn_full"][perm[:h]], E["syn_full"][perm[h:]]), 2)
emb["FD_pca32_syn_vs_real_raw_full"] = round(fd(E["syn_full"], E["real_raw_full"]), 2)
emb["FD_pca32_syn_vs_real_masked_full"] = round(fd(E["syn_full"], E["real_masked_full"]), 2)
pc = rng.permutation(len(E["syn_crop"])); hc = len(pc) // 2
emb["FD_pca32_syncrop_half_vs_half (noise floor)"] = round(fd(E["syn_crop"][pc[:hc]], E["syn_crop"][pc[hc:]]), 2)
emb["FD_pca32_syn_crop_vs_real_crop"] = round(fd(E["syn_crop"], E["real_crop"]), 2)
for g in ("day", "night", "wyze"):
    sel = np.array(real_groups_crop) == g
    if sel.sum() > 3: emb[f"domain_clf_crop_syn_vs_real_{g} (n={sel.sum()})"] = dom_clf(E["syn_crop"], E["real_crop"][sel])
emb["domain_clf_balacc_syn_vs_real_raw_full"] = dom_clf(E["syn_full"], E["real_raw_full"])
emb["domain_clf_balacc_syn_vs_real_masked_full"] = dom_clf(E["syn_full"], E["real_masked_full"])
emb["domain_clf_balacc_syn_crop_vs_real_crop"] = dom_clf(E["syn_crop"], E["real_crop"])
emb["domain_clf_balacc_synval_vs_synseq_full (control)"] = dom_clf(E["syn_full"][:100], E["syn_full"][100:])
# nearest-neighbour: share of real crops whose nearest neighbour (cosine) among syn crops is closer than their nearest real neighbour from ANOTHER video
def nrm(x): return x / np.linalg.norm(x, axis=1, keepdims=True)
sc, rc = nrm(E["syn_crop"]), nrm(E["real_crop"]); sim_s = (rc @ sc.T).max(1)
emb["mean_cos_sim_real_crop_to_nearest_syn_crop"] = round(float(sim_s.mean()), 3)
emb["mean_cos_sim_syn_crop_to_nearest_other_syn_crop"] = round(float(np.sort(sc @ sc.T, 1)[:, -2].mean()), 3)
R["embedding"] = emb; R["embedding_note"] = "yolo11m-cls (ImageNet-1k) embed at 224; FD after joint PCA to 32 dims (n too small for full-dim FID); logistic regression C=0.1, 5-fold stratified CV, balanced accuracy (0.5 = indistinguishable)"
for nm, (a, b, gb) in dict(full=(E["syn_full"], E["real_raw_full"], real_groups_full), crop=(E["syn_crop"], E["real_crop"], real_groups_crop)).items():
    X = np.vstack([a, b]); X = (X - X.mean(0)) / (X.std(0) + 1e-6); lab = ["syn"] * len(a) + list(gb)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for k, (Z, t) in enumerate(((PCA(2).fit_transform(X), "PCA"), (TSNE(2, perplexity=25, random_state=0).fit_transform(X), "t-SNE"))):
        for g, c in (("syn", "C0"), ("day", "C1"), ("night", "C2"), ("wyze", "C3")):
            s = np.array(lab) == g; ax[k].scatter(Z[s, 0], Z[s, 1], s=10, c=c, label=f"{g} ({s.sum()})", alpha=.7)
        ax[k].set_title(f"{t}, yolo11m-cls embeddings, {nm} {'frames (real raw)' if nm == 'full' else 'GT horse crops'}"); ax[k].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{FIG}/e5_embed_{nm}.png", dpi=90); plt.close()
json.dump(R, open(f"{OUT}/e5_domain_gap.json", "w"), indent=1)
print(json.dumps(emb, indent=1))
