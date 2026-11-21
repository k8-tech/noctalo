"""Statistics of the pilot dataset + contact sheet of 12 random (clean frame, overlay) pairs.
python pilot_stats.py [out/pilot]"""
import sys, os, json, glob, random, collections
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "out/pilot")
meta = []
for f in sorted(glob.glob(f"{OUT}/meta_*.json")): meta += json.load(open(f))
N = len(meta); pct = lambda k: f"{k:5d}  {100 * k / N:5.1f}%"
print(f"frames in meta: {N}, files: images {len(os.listdir(OUT+'/images/train'))}, raw {len(os.listdir(OUT+'/raw/train'))}, "
      f"labels {len(os.listdir(OUT+'/labels/train'))}, overlay {len(os.listdir(OUT+'/overlay'))}, masks {len(os.listdir(OUT+'/masks/train'))}")
def table(title, keyf):
    c = collections.Counter(keyf(m) for m in meta); print(f"\n{title}")
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]): print(f"  {str(k):28s}{pct(v)}")
table("Поза", lambda m: m["pose"])
table("Установка камеры", lambda m: m["camera"].get("mount"))
table("Объектив", lambda m: m["camera"].get("lens"))
table("Установка x объектив", lambda m: f'{m["camera"].get("mount")} / {m["camera"].get("lens")}')
table("Соотношение сторон", lambda m: m["camera"].get("aspect"))
table("День / ночь", lambda m: "ночь (ИК)" if m["night"] else "день")
table("Режим света", lambda m: m["scene"].get("light", {}).get("mode"))
print("\nПомехи")
flags = [("haze", "дымка/засветка"), ("ir_glare", "ИК-блик (только ночь)"), ("sharpen", "резкость"), ("cam_jpeg", "JPEG камеры"), ("overlay", "надписи")]
for k, nm in flags: print(f"  {nm:28s}{pct(sum(1 for m in meta if m.get(k)))}")
opt = sum(1 for m in meta if m.get("haze") or m.get("ir_glare") is not None and m.get("ir_glare", 0) > 0.5)
hz = sum(1 for m in meta if m.get("haze"))
print(f"  {'дымка ИЛИ сильный ИК-блик (>0.5)':28s}{pct(opt)}")
print(f"  {'любая из пяти':28s}{pct(sum(1 for m in meta if any(m.get(k) is not None and m.get(k) is not False for k, _ in flags)))}")
vis = np.array([m["visible"] for m in meta]); occ = np.array([m["occluded"] for m in meta])
print(f"\nВидимых точек (v=2) на кадр: среднее {vis.mean():.2f}, медиана {np.median(vis):.0f}, мин {vis.min()}, макс {vis.max()}; "
      f"закрытых/в закрашенной зоне (v=1): среднее {occ.mean():.2f}")
print("   в разрезе: " + "; ".join(f"{p}: {np.mean([m['visible'] for m in meta if m['pose'] == p]):.1f}" for p in sorted(set(m['pose'] for m in meta))))
import nocta_synth as ns
cnt = np.zeros((len(ns.KPT), 3), int)
for m in meta:
    t = open(f"{OUT}/labels/train/{m['image']}.txt").read().split(); v = t[5:]
    assert len(v) == 3 * len(ns.KPT), (m["image"], len(v))
    for j in range(len(ns.KPT)): cnt[j, int(float(v[3 * j + 2]))] += 1
print(f"\nКак часто видна каждая из {len(ns.KPT)} точек (v=2) / v=1 / v=0")
for j, k in enumerate(ns.KPT): print(f"  {j:2d} {k:14s} v2 {cnt[j,2]:5d} {100*cnt[j,2]/N:5.1f}%   v1 {cnt[j,1]:5d} {100*cnt[j,1]/N:5.1f}%   v0 {cnt[j,0]:5d} {100*cnt[j,0]/N:5.1f}%")
# contact sheet: 12 random pairs (clean raw frame | overlay)
rng = random.Random(12345); pick = rng.sample(meta, 12); W = 480; sheet = []
for m in pick:
    a = Image.open(f"{OUT}/raw/train/{m['image']}.jpg"); b = Image.open(f"{OUT}/overlay/{m['image']}.jpg")
    h = int(W * a.height / a.width); a, b = a.resize((W, h)), b.resize((W, h))
    row = Image.new("RGB", (2 * W + 6, h), (30, 30, 30)); row.paste(a, (0, 0)); row.paste(b, (W + 6, 0))
    ImageDraw.Draw(row).text((6, h - 16), m["image"], fill=(255, 255, 0)); sheet.append(row)
cols = 2; rows = [sheet[i:i + cols] for i in range(0, 12, cols)]; out = []
for r in rows:
    hh = max(x.height for x in r); strip = Image.new("RGB", (cols * (2 * W + 6) + (cols - 1) * 12, hh), (0, 0, 0))
    for i, x in enumerate(r): strip.paste(x, (i * (2 * W + 18), 0))
    out.append(strip)
H = sum(s.height for s in out) + 8 * (len(out) - 1); full = Image.new("RGB", (out[0].width, H), (0, 0, 0)); y = 0
for s in out: full.paste(s, (0, y)); y += s.height + 8
os.makedirs(f"{OUT}/stats", exist_ok=True); full.save(f"{OUT}/stats/pairs12.jpg", quality=88); print("\nsheet:", f"{OUT}/stats/pairs12.jpg", full.size)
json.dump([m["image"] for m in pick], open(f"{OUT}/stats/pairs12.json", "w"))
