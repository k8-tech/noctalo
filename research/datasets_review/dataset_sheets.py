"""Contact sheets with keypoints for each external horse dataset, coloured by how each point maps to NOCTALO-22.

Usage: python dataset_sheets.py <src_dir> <out_dir>
src_dir = flat folder of samples (prefixes ext_, mu_, varen_, pferd_, dlc_, haf_, noc_, real_) + keypoint_maps_external.json.
Colours: green = exact NOCTALO-22 point, orange = approximate / check, blue = S37 extra point (not in NOCTALO-22),
grey = source point with no NOCTALO equivalent, white text = point name.
"""
import glob, json, os, sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
F_SMALL = ImageFont.truetype(FONT, 13)
F_CAP = ImageFont.truetype(FONT, 18)
F_TITLE = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
GREEN, ORANGE, BLUE, GREY = (40, 220, 60), (255, 150, 0), (60, 140, 255), (150, 150, 150)
N22 = ["l_eye", "r_eye", "nose", "neck", "tail_base", "l_shoulder", "l_carpus", "l_front_hoof", "r_shoulder", "r_carpus",
       "r_front_hoof", "l_stifle", "l_hock", "l_hind_hoof", "r_stifle", "r_hock", "r_hind_hoof", "l_ear", "r_ear",
       "withers", "croup", "tail_tip"]
S37 = N22 + ["neck_base", "l_elbow", "r_elbow", "l_tuber_coxae", "r_tuber_coxae", "l_hind_fetlock", "r_hind_fetlock",
             "l_front_fetlock", "r_front_fetlock", "l_ischium", "r_ischium", "l_hind_heel", "r_hind_heel", "throat", "mid_back"]
MAPS = json.load(open(os.path.join(SRC, "keypoint_maps_external.json")))
TILE_H = 380


def quality(scheme, i):
    q = MAPS.get(scheme, {}).get("quality", {}).get(str(i), "exact")
    return "exact" if q == "exact" else "approx"


def draw_points(img, pts, short=True):
    """pts: list of (x, y, colour, label). Returns PIL image scaled to TILE_H."""
    h, w = img.shape[:2]
    s = TILE_H / h
    im = Image.fromarray(cv2.cvtColor(cv2.resize(img, (int(w * s), TILE_H)), cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    for x, y, col, lab in pts:
        x, y = x * s, y * s
        r = 4
        d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(0, 0, 0))
        if lab:
            d.text((x + 5, y - 7), lab, font=F_SMALL, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def crop_box(img, pts, box=None, pad=0.15):
    """Crop to the horse so small horses are readable; returns img, shifted pts."""
    xs = [p[0] for p in pts] + ([box[0], box[2]] if box else [])
    ys = [p[1] for p in pts] + ([box[1], box[3]] if box else [])
    if not xs:
        return img, pts
    h, w = img.shape[:2]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    px, py = (x1 - x0) * pad + 20, (y1 - y0) * pad + 20
    x0, y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
    x1, y1 = int(min(w, x1 + px)), int(min(h, y1 + py))
    return img[y0:y1, x0:x1], [(x - x0, y - y0, c, l) for x, y, c, l in pts]


def sheet(name, title, tiles, lines):
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    tw = max(t.width for t in tiles)
    W = max(tw * cols, 1500)
    cap_h = 40 + 26 * len(lines)
    S = Image.new("RGB", (W, 50 + rows * (TILE_H + 8) + cap_h), (25, 25, 25))
    d = ImageDraw.Draw(S)
    d.text((12, 10), title, font=F_TITLE, fill=(255, 255, 255))
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        S.paste(t, (c * (W // cols) + (W // cols - t.width) // 2, 50 + r * (TILE_H + 8)))
    y = 50 + rows * (TILE_H + 8) + 10
    legend = [("точное соответствие NOCTALO-22", GREEN), ("приблизительное", ORANGE), ("доп. точка S37", BLUE),
              ("нет в NOCTALO", GREY)]
    x = 12
    for lab, col in legend:
        d.ellipse([x, y + 4, x + 12, y + 16], fill=col)
        d.text((x + 18, y), lab, font=F_CAP, fill=(230, 230, 230))
        x += 30 + int(d.textlength(lab, font=F_CAP))
    for i, ln in enumerate(lines):
        d.text((12, y + 30 + 26 * i), ln, font=F_CAP, fill=(230, 230, 230))
    S.save(os.path.join(OUT, name + ".jpg"), quality=88)
    print("wrote", name)


def short(n):
    return n.replace("_front", "F").replace("_hind", "H").replace("_hoof", "hoof")


# ---------- external real sets already converted to S37 (ext_real_v1) ----------
INST = json.load(open(os.path.join(SRC, "ext_instances.json")))
SCHEME = {"aptv2": "ap10k", "ap10k": "ap10k", "animal_pose": "animal_pose", "horse30": "horse30"}
TITLES = {"aptv2": "APTv2 (видео YouTube, 17 точек AP-10K)", "ap10k": "AP-10K (фото, 17 точек)",
          "animal_pose": "Animal-Pose (VOC + свои фото, 20 точек)", "horse30": "Horse-30 / Horse-10 (видео сбоку, 22 своих точки, только ближняя сторона)"}
for src in ["aptv2", "ap10k", "animal_pose", "horse30"]:
    L = [d for d in INST if d["source"] == src and not d.get("drop_default")]
    tiles = []
    for im in sorted({d["image"] for d in L})[:6]:
        f = glob.glob(os.path.join(SRC, f"ext_{im}.*"))[0]
        img = cv2.imread(f)
        pts, boxes = [], []
        for d in [d for d in L if d["image"] == im]:
            boxes.append(d["box"])
            for i, (x, y, v) in enumerate(d["kp37"]):
                if v <= 0:
                    continue
                col = BLUE if i >= 22 else (GREEN if quality(SCHEME[src], i) == "exact" else ORANGE)
                pts.append((x, y, col, short(S37[i])))
        b = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        img, pts = crop_box(img, pts, b)
        tiles.append(draw_points(img, pts))
    m = MAPS[SCHEME[src]]["map"]
    have = [N22[int(k)] for k, v in m.items() if v is not None and not k.startswith("_")]
    miss = [n for n in N22 if n not in have]
    sheet(f"ext_{src}", TITLES[src], tiles,
          [f"Из 22 точек NOCTALO даёт {len(have)}. Нет: {', '.join(miss)}",
           "Точки показаны после перевода в нашу схему (datasets/ext_real_v1, S37)."])

# ---------- Mu 2020 synthetic (projected mesh vertices) ----------
mu = MAPS["mu2020_tigdog18"]
tiles = []
for f in sorted(glob.glob(os.path.join(SRC, "mu_*_img.png")))[:6]:
    img = cv2.imread(f)
    kp = np.load(f[: -len("_img.png")] + "_kpts.npy")
    inv = {v: int(k) for k, v in mu["map"].items() if v is not None}
    pts = []
    for j, vi in enumerate(mu["vertex_idx"]):
        x, y, vis = kp[vi]
        if j in inv:
            n = inv[j]
            col = GREEN if quality("mu2020_tigdog18", n) == "exact" else ORANGE
            pts.append((x, y, col, short(N22[n])))
        else:
            pts.append((x, y, GREY, mu["source"][j]))
    tiles.append(draw_points(img, pts))
miss = [N22[int(k)] for k, v in mu["map"].items() if v is None]
sheet("mu2020_synthetic", "Mu et al. 2020: синтетические лошади (18 вершин меша, схема TigDog)", tiles,
      [f"Нет: {', '.join(miss)}. nose = подбородок (приблизительно).", "Точка 7 «rump» без имени в репозитории авторов."])

# ---------- VarenPoser / 4DEquine ----------
V = json.load(open(os.path.join(SRC, "varen_meta.json")))
kp = np.array(V["keypoint_2d"])
tiles = []
for f in sorted(glob.glob(os.path.join(SRC, "varen_0*.jpg"))):
    i = int(os.path.basename(f)[6:10])
    img = cv2.imread(f)
    h, w = img.shape[:2]
    pts = []
    for j, (x, y, c) in enumerate(kp[i]):
        if c > 0:
            # meta coords are in the 256 crop if <=w, else in full frame: use bbox to shift
            if x > w or y > h:
                bx = V["bbox"][i]
                x, y = (x - bx[0]) * w / max(1, bx[2] - bx[0]), (y - bx[1]) * h / max(1, bx[3] - bx[1])
            pts.append((x, y, GREY, str(j)))
    tiles.append(draw_points(img, pts))
sheet("varenposer_4dequine", "VarenPoser / 4DEquine (CVPR 2026): VAREN-рендер на случайных фонах, 21 точка", tiles,
      ["Имена 21 точки не документированы: показаны индексы. Схема по виду: уши, глаза, нос, бок шеи, хвост, суставы ног, копыта.",
       "Скачан 1 шард из 1171 (600 кадров одной последовательности)."])

# ---------- PFERD ----------
Z = np.load(os.path.join(SRC, "pferd_kp.npz"), allow_pickle=True)
labels = [str(s).split("_", 1)[1].rsplit("_", 1)[0] for s in Z["labels"]]
pm = MAPS["pferd_markers"]["map"]
want = {}
for k, v in pm.items():
    if v:
        for name in v:
            want[name] = int(k)
cap = cv2.VideoCapture(os.path.join(SRC, "pferd_seg.mp4"))
tiles = []
for fr in [0, 400, 800, 1200, 1600, 2000]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, img = cap.read()
    if not ok:
        continue
    pts = []
    for j, n in enumerate(labels):
        x, y = Z["kp2d"][fr, j]
        if not np.isfinite(x) or x <= 0:
            continue
        if n in want:
            k = want[n]
            q = MAPS["pferd_markers"].get("quality", {}).get(str(k), "exact")
            pts.append((x, y, GREEN if q == "exact" else ORANGE, short(N22[k])))
        else:
            pts.append((x, y, GREY, ""))
    img, pts = crop_box(img, pts)
    tiles.append(draw_points(img, pts))
sheet("pferd", "PFERD (Sci Data 2024): мокап 132 маркера, 10 камер; кадр видео сегментации", tiles,
      ["21 из 22 точек NOCTALO есть как маркеры (нет tail_tip). Маркеры на коже: центры суставов глубже на 2–8 см.",
       "RGB-видео (332 ГБ) не скачано; показаны кадры маски сегментации DEMO ID_1 с 2D-проекцией маркеров."])

# ---------- DLC_Horse gait (DLC predictions, not GT) ----------
import pandas as pd
DLC = {"Nostril": ("nose", ORANGE), "Poll": ("neck", GREEN), "Withers": ("withers", GREEN), "LeftKnee": ("l_carpus", GREEN),
       "RightKnee": ("r_carpus", GREEN), "LeftHock": ("l_hock", GREEN), "RightHock": ("r_hock", GREEN),
       "LeftFrontHoof": ("l_front_hoof", GREEN), "RightFrontHoof": ("r_front_hoof", GREEN), "LeftHindHoof": ("l_hind_hoof", GREEN),
       "RightHindHoof": ("r_hind_hoof", GREEN), "Hip": ("tuber_coxae", BLUE), "LeftFrontFetlock": ("l_front_fetlock", BLUE),
       "RightFrontFetlock": ("r_front_fetlock", BLUE), "LeftHindFetlock": ("l_hind_fetlock", BLUE), "RightHindFetlock": ("r_hind_fetlock", BLUE)}
tiles = []
for f in sorted(glob.glob(os.path.join(SRC, "dlc_*.avi"))):
    D = pd.read_hdf(f[:-4] + ".h5")
    cap = cv2.VideoCapture(f)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for fr in [n // 6, n // 2, 5 * n // 6]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        if not ok:
            continue
        row = D.iloc[fr]
        pts = []
        for bp, (nm, col) in DLC.items():
            sc = row.xs(bp, level=1)
            x, y, l = float(sc.iloc[0]), float(sc.iloc[1]), float(sc.iloc[2])
            if l > 0.5:
                pts.append((x, y, col, short(nm)))
        img, pts = crop_box(img, pts)
        tiles.append(draw_points(img, pts))
sheet("dlc_horse_gait", "DLC_Horse (Niknejad): стереовидео шага на дорожке, 16 точек (предсказания DLC, не ручная разметка)", tiles,
      ["Есть 11 из 22: нос (ноздря, прибл.), затылок, холка, запястья, скакательные, 4 копыта. Нет: глаза, уши, плечи, колени (stifle), хвост, круп.",
       "Hip = маклок (tuber coxae), fetlocks = путовые: это доп. точки S37. Лицензии нет: только для внутренних исследований."])

# ---------- HAF 2024 face crops ----------
tiles = []
for f in sorted(glob.glob(os.path.join(SRC, "haf_*.png")))[:6]:
    tiles.append(draw_points(cv2.imread(f), []))
sheet("haf2024_pain_faces", "HAF 2024: кропы морды, боль / нет боли (605 кадров, CC BY 4.0)", tiles,
      ["Ключевых точек нет, только метка pain / no pain по видео. Для позы не годится; полезно для отдельной задачи боли по морде.",
       "Есть и полные видео (Zenodo 14547730, 20 видео, 611 МБ, CC BY 4.0) — не скачивали."])

# ---------- NOCTALO reference: synthetic v11m2 + real ----------
def yolo_pts(txt, w, h, names):
    out = []
    for line in open(txt):
        a = [float(x) for x in line.split()]
        k = np.array(a[5:]).reshape(-1, 3)
        for i, (x, y, v) in enumerate(k):
            if v > 0:
                out.append((x * w, y * h, BLUE if i >= 22 else GREEN, short(names[i])))
        bx = [(a[1] - a[3] / 2) * w, (a[2] - a[4] / 2) * h, (a[1] + a[3] / 2) * w, (a[2] + a[4] / 2) * h]
    return out, bx

tiles = []
for f in sorted(glob.glob(os.path.join(SRC, "noc_*.jpg")))[:6]:
    img = cv2.imread(f)
    pts, bx = yolo_pts(f[:-4] + ".txt", img.shape[1], img.shape[0], S37)
    img, pts = crop_box(img, pts, bx, pad=0.1)
    tiles.append(draw_points(img, pts))
sheet("noctalo_v11m2_synthetic", "NOCTALO v0.11m2 (наша синтетика), схема S37 = NOCTALO-22 + 15 доп. точек", tiles,
      ["Эталон для сравнения: все 22 точки + 15 доп. (синие). Кадры обрезаны по лошади."])
tiles = []
for f in sorted(glob.glob(os.path.join(SRC, "real_*.jpg"))):
    img = cv2.imread(f)
    pts, bx = yolo_pts(f[:-4] + ".txt", img.shape[1], img.shape[0], N22)
    tiles.append(draw_points(img, pts))
sheet("noctalo_real_val", "Наши реальные кадры (val, разметка ИИ, NOCTALO-22)", tiles,
      ["Целевой домен: CCTV в деннике, сверху/из угла, день и ночь ИК."])
