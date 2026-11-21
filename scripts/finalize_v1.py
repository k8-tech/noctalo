"""Package, check and describe dataset v1.  python finalize_v1.py [--no-seq]
Reads out/v1/chunk_01..10 (stills; 1-9 train, 10 val) and out/v1_seq (test series), writes datasets/noctalo22_v1/ with images, labels, test_sequences,
meta.json, stats.md, data.yaml, README.md, sheets/. Also runs every check of stage 4 (report: checks.json and the stats.md header)."""
import os, sys, json, glob, shutil, hashlib, random, collections, subprocess, datetime, re
import numpy as np, cv2
from PIL import Image, ImageDraw
SRC, SEQ, DST = "out/v1", "out/v1_seq", "datasets/noctalo22_v1"
KPT = ["l_eye","r_eye","nose","neck","tail_base","l_shoulder","l_carpus","l_front_hoof","r_shoulder","r_carpus","r_front_hoof","l_stifle","l_hock","l_hind_hoof",
       "r_stifle","r_hock","r_hind_hoof","l_ear","r_ear","withers","croup","tail_tip"]
FLIP = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13, 18, 17, 19, 20, 21]
SEQS = "--no-seq" not in sys.argv
if os.path.exists(DST): shutil.rmtree(DST)
for d in ("images/train", "images/val", "labels/train", "labels/val", "sheets", "overlay_val"): os.makedirs(f"{DST}/{d}")
meta = []; src_of = {}
for c in range(1, 11):
    d = f"{SRC}/chunk_{c:02d}"; split = "train" if c <= 9 else "val"
    mf = glob.glob(f"{d}/meta_*.json")
    if not mf: print("MISSING chunk", c); continue
    for m in json.load(open(mf[0])):
        n = m["image"]; shutil.copy(f"{d}/images/train/{n}.jpg", f"{DST}/images/{split}/{n}.jpg"); shutil.copy(f"{d}/labels/train/{n}.txt", f"{DST}/labels/{split}/{n}.txt")
        m = dict(m, split=split, chunk=c); m.pop("vis_check", None) if False else None; meta.append(m); src_of[n] = (d, split)
json.dump(meta, open(f"{DST}/meta.json", "w"), indent=1)
# ------------------------------------------------------------------ checks
res = collections.OrderedDict(); bad = collections.defaultdict(list)
imgs = {s: sorted(glob.glob(f"{DST}/images/{s}/*.jpg")) for s in ("train", "val")}
res["images"] = {s: len(v) for s, v in imgs.items()}
hashes = collections.defaultdict(list); thumbs = collections.defaultdict(list)
for s, fl in imgs.items():
    for f in fl:
        n = os.path.basename(f)[:-4]; lf = f"{DST}/labels/{s}/{n}.txt"
        if not os.path.exists(lf): bad["no_label"].append(n); continue
        t = open(lf).read().split(); W, H = Image.open(f).size
        if len(t) != 71: bad["not_71"].append(n); continue
        v = [float(x) for x in t]; coords = v[1:]
        box = v[1:5]; kp = np.array(v[5:]).reshape(22, 3)
        if any(not (0 <= x <= 1) for x in box) or any(not (0 <= x <= 1) for x in kp[:, :2].ravel()): bad["coord_range"].append(n)
        if any(k[2] == 0 and (k[0] != 0 or k[1] != 0) for k in kp): bad["v0_not_00"].append(n)
        if min(box[2] * W, box[3] * H) < 24 - 1e-6: bad["box_lt24"].append(n)
        if sum(1 for k in kp if k[2] == 2) < 3: bad["v2_lt3"].append(n)
        hashes[hashlib.md5(open(f, "rb").read()).hexdigest()].append(n)
        thumbs[hashlib.md5(cv2.resize(cv2.imread(f, 0), (16, 12), interpolation=cv2.INTER_AREA).tobytes()).hexdigest()].append(n)
res["no_label_txt"] = len(bad["no_label"]); res["not_71_numbers"] = len(bad["not_71"]); res["coord_outside_0_1"] = len(bad["coord_range"])
res["v0_with_nonzero_xy"] = len(bad["v0_not_00"]); res["box_lt_24px"] = len(bad["box_lt24"]); res["v2_lt_3"] = len(bad["v2_lt3"])
res["duplicate_images_md5"] = sum(len(v) - 1 for v in hashes.values() if len(v) > 1); res["near_duplicates_16x12_thumb"] = sum(len(v) - 1 for v in thumbs.values() if len(v) > 1)
res["orphan_labels"] = sum(1 for s in ("train", "val") for f in glob.glob(f"{DST}/labels/{s}/*.txt") if not os.path.exists(f"{DST}/images/{s}/{os.path.basename(f)[:-4]}.jpg"))
res["bad_names"] = {k: v[:5] for k, v in bad.items()}
# numeric visibility check on 50 random frames that have the marker pass (chunks 1 and 10 render it for every frame)
vf = [m for m in meta if "vis_check" in m]; random.Random(7).shuffle(vf); vf = vf[:50]; agree = fv = fo = skip = 0; per = {k: [0, 0, 0] for k in KPT}
for m in vf:
    for k in KPT:
        v, seen, alone = m["vis_check"][k][:3]
        if v == 0 or alone < 4: skip += 1; continue
        mk = seen >= 4 and seen >= 0.05 * alone
        if (v == 2) == mk: agree += 1; per[k][0] += 1
        elif v == 2: fv += 1; per[k][1] += 1
        else: fo += 1; per[k][2] += 1
res["visibility_check_50_frames"] = dict(frames=len(vf), compared=agree + fv + fo, agree=agree, false_visible=fv, false_occluded=fo, skipped=skip, agree_pct=round(100 * agree / max(1, agree + fv + fo), 1))
# ------------------------------------------------------------------ test sequences
seqinfo = []
if SEQS and os.path.isdir(SEQ):
    sm = {m["image"]: m for f in glob.glob(f"{SEQ}/meta_series_*.json") for m in json.load(open(f))}
    for sid in sorted({m["series"] for m in sm.values()}):
        od = f"{DST}/test_sequences/{sid}"; [os.makedirs(f"{od}/{d}") for d in ("images", "labels")]
        names = sorted(n for n, m in sm.items() if m["series"] == sid); gt = []; acts = []; vw = None
        for n in names:
            shutil.copy(f"{SEQ}/images/train/{n}.jpg", f"{od}/images/{n}.jpg"); shutil.copy(f"{SEQ}/labels/train/{n}.txt", f"{od}/labels/{n}.txt")
            gt.append(json.load(open(f"{SEQ}/truth/{n}.json"))); m = sm[n]
            acts.append(dict(image=n, frame=m["frame"], t=m["t"], pose_label=m["posture"], clip=m["clip"], clip_phase=m["clip_phase"], actions=m["actions"]))
            t = open(f"{od}/labels/{n}.txt").read().split(); assert len(t) == 71
        json.dump(dict(series=sid, fps=5, frames=gt), open(f"{od}/gt.json", "w"), indent=1)
        info = json.load(open(f"{SEQ}/clips/{sid}.json")); json.dump(dict(series=sid, what=info["what"], fps=5, segments=info["segments"], frames=acts), open(f"{od}/actions.json", "w"), indent=1, ensure_ascii=False)
        ov = [cv2.imread(f"{SEQ}/overlay/{n}.jpg") for n in names]; h, w = ov[0].shape[:2]; vw = cv2.VideoWriter(f"{od}/preview.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5, (w - w % 2, h - h % 2))
        for im in ov:
            for _ in range(1): vw.write(im[:h - h % 2, :w - w % 2])
        vw.release(); seqinfo.append((sid, len(names), info["what"], sm[names[0]]["stall_name"], sm[names[0]]["scene"]["light"].get("preset"), sm[names[0]]["scene"]["horse"]["coat"]))
res["test_sequences"] = [dict(id=a, frames=b, what=c, stall=d, light=e, coat=f) for a, b, c, d, e, f in seqinfo]
# ------------------------------------------------------------------ stats
def tab(counter, title, order=None):
    ks = order or sorted(counter, key=lambda k: -counter[k]); return f"### {title}\n\n| значение | кадров |\n|---|---|\n" + "\n".join(f"| {k} | {counter[k]} |" for k in ks) + "\n"
C = lambda f: collections.Counter(f(m) for m in meta)
sc = lambda m: m["scene"]; lg = lambda m: m["scene"]["light"]
L = ["# Статистика датасета noctalo22_v1\n", f"Кадров: train {res['images']['train']}, val {res['images']['val']}; серий: {len(seqinfo)} (по {seqinfo[0][1] if seqinfo else 0} кадров).\n", "## Проверки\n", "```json", json.dumps({k: v for k, v in res.items() if k != "test_sequences"}, indent=1, ensure_ascii=False), "```\n", "## Группы по meta (train + val)\n"]
L.append(tab(C(lambda m: f"{m['stall_preset']:02d} {m['stall_name']}"), "Шаблон денника", None))
L.append(tab(C(lambda m: (m.get("pose_info") or {}).get("base", m["pose"])), "Базовая поза"))
L.append(tab(C(lambda m: (m.get("pose_info") or {}).get("group", "?")), "Группа поз"))
L.append(tab(C(lambda m: sc(m)["horse"]["coat"]), "Масть"))
L.append(tab(C(lambda m: sc(m)["horse"]["pattern"] or "none"), "Узор"))
L.append(tab(C(lambda m: lg(m).get("preset")), "Пресет света"))
L.append(tab(C(lambda m: lg(m).get("category")), "Категория света"))
L.append(tab(C(lambda m: "ночь (ИК)" if m["night"] else "день / свет"), "День / ночь"))
L.append(tab(C(lambda m: f"{m['camera']['mount']}"), "Установка камеры")); L.append(tab(C(lambda m: m["camera"]["lens"]), "Объектив")); L.append(tab(C(lambda m: m["camera"]["aspect"]), "Соотношение сторон"))
L.append(tab(C(lambda m: (m.get("crop") or {}).get("kind", "полная лошадь")), "Обрезка"))
L.append(tab(C(lambda m: m["split"]), "Выборка"))
kc = np.zeros((22, 3), int)
for s in ("train", "val"):
    for f in glob.glob(f"{DST}/labels/{s}/*.txt"):
        kp = np.array(open(f).read().split()[5:], float).reshape(22, 3)
        for j in range(22): kc[j, {2: 0, 1: 1, 0: 2}[int(kp[j, 2])]] += 1
L.append("### Точки: видна / закрыта / вне кадра (по файлам разметки)\n\n| точка | v=2 видна | v=1 закрыта | v=0 вне кадра |\n|---|---|---|---|\n" + "\n".join(f"| {KPT[j]} | {kc[j,0]} | {kc[j,1]} | {kc[j,2]} |" for j in range(22)) + f"\n| ВСЕГО | {kc[:,0].sum()} | {kc[:,1].sum()} | {kc[:,2].sum()} |\n")
rs = collections.Counter(); 
for m in meta:
    for r, k in (m.get("not_visible_reasons") or {}).items(): rs[r] += k
L.append(tab(rs, "Причины невидимости (число точек)"))
mins = dict(stall=min(C(lambda m: m["stall_preset"]).values()), pose_base=min(C(lambda m: (m.get("pose_info") or {}).get("base", "?")).values()), coat=min(C(lambda m: sc(m)["horse"]["coat"]).values()), light=min(C(lambda m: lg(m).get("preset")).values()))
L.append(f"### Минимумы (цель: денник 25, поза 15, масть 10, свет 10)\n\n{json.dumps(mins)}\n"); res["minimums"] = mins
fs = [m["frame_s"] for m in meta if "frame_s" in m]; res["frame_s_mean"] = round(float(np.mean(fs)), 2) if fs else None
open(f"{DST}/stats.md", "w").write("\n".join(L)); json.dump(res, open(f"{DST}/checks.json", "w"), indent=1, ensure_ascii=False)
# ------------------------------------------------------------------ sheets
def sheet(names, folder, cols, cw, out):
    ims = [Image.open(f"{folder(n)}/{n}.jpg").convert("RGB") for n in names]; ch = int(cw * 0.75); rows = (len(ims) + cols - 1) // cols
    S = Image.new("RGB", (cols * cw, rows * ch)); 
    for i, im in enumerate(ims): S.paste(im.resize((cw, ch)), ((i % cols) * cw, (i // cols) * ch))
    S.save(out, quality=88)
rnd = random.Random(3); allm = [m["image"] for m in meta]; pick = rnd.sample(allm, 24)
sheet(pick, lambda n: f"{DST}/images/{src_of[n][1]}", 6, 320, f"{DST}/sheets/contact_clean_24.jpg")
sheet(rnd.sample(allm, 12), lambda n: f"{src_of[n][0]}/overlay", 4, 480, f"{DST}/sheets/contact_overlay_12.jpg")
for sid, *_ in seqinfo[:3]:
    ns_ = sorted(os.listdir(f"{DST}/test_sequences/{sid}/images"))[::3][:7]
    sheet([n[:-4] for n in ns_], lambda n: f"{SEQ}/overlay", 7, 240, f"{DST}/sheets/{sid}_strip.jpg")
# ------------------------------------------------------------------ data.yaml, README
names = re.search(r"kpt_names:.*", open("configs/noctalo22-pose.yaml").read(), re.S).group(0)
names = names.split("# Skeleton")[0].rstrip()
open(f"{DST}/data.yaml", "w").write(f"""# NOCTALO-22 dataset v1 (synthetic). Ultralytics YOLO pose.
path: {os.path.abspath(DST)}
train: images/train
val: images/val
test:
names:
  0: horse
kpt_shape: [22, 3]
flip_idx: {FLIP}

{names}
""")
try: commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "нет коммита"
except Exception: commit = "нет"
t0 = open(f"{SRC}/started.txt").read().strip(); fin = open(f"{SRC}/progress.log").read().strip().splitlines()[-1] if os.path.exists(f"{SRC}/progress.log") else "?"
open(f"{DST}/README.md", "w").write(f"""# noctalo22_v1

Синтетический датасет NOCTALO-22 (22 точки лошади, YOLO pose), версия 1.

- train {res['images']['train']} кадров (seed 101-109, по 100), val {res['images']['val']} кадров (seed 201); реальные кадры сюда не входят.
- images/, labels/: кадры 640x480 или 640x360 с закрашенной серым зоной вне денника (то, что видит модель), разметка YOLO pose.
- test_sequences/seq_01...: {len(seqinfo)} серии по 20 кадров, 5 кадров/с (каждая: один денник, камера, лошадь, анимация); в каждой images, labels, gt.json (истинные координаты 22 точек и причины невидимости), actions.json (поза и действия по кадрам), preview.mp4 (кадры с разметкой). Каждая серия: 20 кадров = 4 с при 5 кадров/с (в задании было 8 с: число кадров и частота взяты как первичные).
- meta.json: параметры каждого кадра (денник, поза, масть, свет, камера, обрезка, план балансировки, время рендера). stats.md: статистика и результаты проверок. checks.json: результаты проверок. sheets/: контактные листы. data.yaml: пути, kpt_shape, flip_idx, kpt_names.
- Генератор: gen.py (версия 0.8 + пресеты света lighting.py, balanced plan make_plan.py, серии series.py), коммит: {commit}.
- Команда: см. run_v1.sh (`gen.py <папка> 100 <seed> --features all,stalls,crops --stall-share 1 --crop-share 0.3 --pose-source mix --lighting 1 --plan <plan>`).
- Дата: {datetime.date.today()}; старт рендера: {t0}; последний чанк: {fin}. Среднее время на принятый кадр: {res['frame_s_mean']} с.
- Баланс: каждый шаблон денника 40 раз, каждая базовая поза не меньше 15, каждая масть не меньше 10, каждый пресет света не меньше 10. Группы поз из-за минимума 15 на каждую из 43 базовых поз: stand 39,5% / trans 31,5% / lie 19,5% / eat 9,5% (в sampler.DIST 45/15/25/15).
""")
print(json.dumps({k: v for k, v in res.items()}, indent=1, ensure_ascii=False)[:3000])
