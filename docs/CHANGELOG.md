# NOCTALO-22 — прототип генератора синтетики (шаги 3–6, версия 0.6)

Прототип проверяет самое рискованное место пайплайна: что разметка точно совпадает с отрендеренной картинкой при «рыбьем глазе», при помехах и при маске зоны денника. Лошадь процедурная: анатомические объёмы, слитые в одну гладкую шкуру, с гривой, хвостом, копытами и шестью мастями. На настоящую она похожа силуэтом и пропорциями, но не шерстью и не деталями.

Изменения в 0.6: разнообразие сцен (раздел «Версия 0.6» ниже): камеры и объективы, процедурные стены и полы, интерьер, лошади, свет. Изменения в 0.5: позы и анимации для 14 действий, режим клипов в `gen.py` (раздел «Клипы»). Изменения в 0.4: риггованная модель лошади из `assets/horse-rigged.blend` вместо процедурной (процедурная осталась запасным вариантом), рендер на GPU через Metal, видимость точек по группам кожи и полусфере над точкой, бокс по пикселям, числовая проверка видимости маркерами. Раздел «Версия 0.4» ниже описывает новое; разделы после него относятся к процедурной лошади 0.3.

Изменения в 0.3: новая модель лошади, зона денника по полу и стенам, точки в закрашенной области получают v=1, проверка бокса против попиксельной маски. В 0.2: соседняя лошадь, человек, ведро и кормушка, попона, эффекты камеры, наложения.

## Version 0.11m3: walking laps, 4-beat footfall, swing-leg reach (2026-12-16)

Why: in v0.11m2 the horse barely walked. In the demo clips 43-46 of 60 frames were `turn_haunch` fallbacks; across the v11m2 data the
withers moved half as much as in v11m. At 8 fps no 12 s clip passed the leg QA. A 30 Hz check (`NOCTA_MDIAG=1`) showed why: every
break was on a SWING leg (cannon stretch, stifle / hock opened past the limits), often with both fores or both hinds in the air at once.
At 5 fps those frames were simply skipped. On by default (`NOCTA_WALKLAP=1`); `NOCTA_WALKLAP=0` restores v0.11m2.

- `motion.py` walk now follows a **lap track**: the largest superellipse around the box centre on which the rest footprint keeps the
  wall margin (pure pursuit, 1.3 m look-ahead, CW or CCW). The speed comes from the stance sweep that the reach envelope allows
  (fore-aft and lateral), so tight arcs are walked slowly instead of braking hard.
- **Footfall timing**: the stride fits the used part of the envelope (landing at 0.78 of the front edge, lift at 0.72 of the back
  edge). Landings use the commanded body motion, so the old feedback loop is gone (braked body -> short landing -> earlier brake).
  A hoof ahead of its home is never re-stepped, and cadence is 1.0-1.25 s per stride. Straight walk: brake 30-40 % -> 1-5 % of steps.
- **4-beat rule**: a walk beat waits while the other fore / hind is in the air (up to T/3). No more "both fores off the ground".
- `_legfix`: swinging legs count in the trunk drop, so the withers no longer jump up at lift-off. A swinging hoof that is still out of
  reach is pulled towards the shoulder or hip.
- Result (12 s walk scripts, 30 Hz leg QA, 360 frames): 0 bad frames in double stall 10 and stall 3, walk 92 %, body path 3.0-3.1 m.
  A remaining limit: the lateral reach of the rig's legs (8 / 14 cm in / out) caps the speed on box-sized circles. In 4-4.5 m boxes the
  horse covers about 0.5-0.6 box lengths in 12 s, not 2. Stall 21 still has 6 / 360 bad frames in a fallback `turn_haunch`
  (planted fore, 3 % stretch). Turns were not reworked.
- Tools: `scripts/tools/motion_sim.py` tests the planner without Blender. It loads a fixture written by gen.py with `NOCTA_MDUMP=<pkl>`
  and reports walk share, path, brake share and frames with both fores / hinds in the air. `scripts/tools/dry_report.py` summarises a
  `--dry 1` json (the dry json now also holds t, body and the phase of each foot). `scripts/tools/demo_video.py` builds the demo MP4s.

## Version 0.10s: series training dataset (2026-12-13)

- `scripts/make_series_plan.py`: plans of 30-40 frame series (standing and walking only, 70 % day / 30 % night). Every series has
  its own stall, coat, light and camera mount. Val is made of whole series with stalls and coats that train does not use.
- `gen.py --series <plan.json>`: series from a JSON plan. A walk can run several slow cycles (0.6x speed) and is steered so that
  the horse stays inside the stall. Stand and eat segments continue from where the walk ended.
- `series.segment_of()`; frame plans accept a per-series `nframes`.
- New scripts: `train_v10s.py`, `eval_v10s.py` (held-out series with jitter, test100 standing frames, real frames),
  `metrics_table.py` (old model compared with new) and `run_overnight_v10s.sh` (render, pack, train and evaluate in one run).
- Docs: GENERATION.md section 7.

## Version 0.10: realistic stalls, lying poses, more standing poses, horse size, less noise (2026-12-12)

Driven by Lex's review of the v0.9 trial batch and reference frames (the stall-26 natural renders were judged good). Everything below applies to
the CCTV profile (`--cctv 1`, `make_plan --profile cctv`); `NOCTA_REAL_SCENE=0` turns the stall changes off. Full description of the pipeline:
docs/GENERATION.md.

- **Realistic stalls** (`stalls.py`, `variety.py`, `make_plan.py`). The relief bedding of the natural mode (`bedding.py`: an uneven ground mesh
  with straw / hay strands, shavings or soil clods) now covers the stall floor in the CCTV profile; rubber-mat floors are the exception.
  - Wall paint, plaster and metal are desaturated to 40–70 % saturation, and wood and brick to 75–100 %. Floor materials go to 55–85 %.
  - Hay nets appear in 25 % of stalls (was 55 %) and hay piles in 20 % (was 50 %).
  - Stall 26, the box rebuilt from the real camera frames, now takes 30 % of the train / val_iid frames (`--ref-share`).
- **Horse size.** In the v0.9 trial the median box area was 0.16–0.19 of the frame, against 0.118 for the real frames.
  - Template footprints are scaled by 1.05–1.3 and capped at 5.6 m. The real boxes are 3.6–4.5 m and the templates were on the small side.
  - The CCTV lens HFOV is 95–128° (it was 90–125°).
  - The spread of sizes is kept (horse near the camera wall, small horse at the far wall). See the batch table below.
- **Lying poses** (`poses2/base_poses.py`, `poses2/sampler.py`, `poses2/horse_skel.py`).
  - Sternal: the body leans 12° onto one hip, both hind legs fold to the upper side (the upper one along the belly with the hoof near the
    elbow, the lower one under the belly), and the forelegs fold under the chest. The old poses were symmetric "frog" poses with both hind
    legs splayed, which a horse does not do and which is very visible from a high camera.
  - Lateral: roll 82° instead of 90°, so the legs come down to the bedding. The legs are relaxed and slightly flexed, the upper legs rest
    over the lower ones, and the head lies flat.
  - The sampler no longer blends poses whose body roll differs by more than 30°. In v0.9, half the lateral frames were a blend with a
    sternal pose: a horse half-rolled with the legs in the air.
  - Plan clip snapshots no longer include "roll" (on the back, legs up).
  - Plausibility check, lying only: hooves and legs may press 7 cm into the bedding. A folded hind cannon may overlap the thigh by
    17 cm (soft tissue).
- **More standing / eating poses.** 8 new base poses: look_over_shoulder, doze_head_low, stand_wide_front, stand_nose_forward,
  stand_alert_tail_up, groom_foreleg (class other), eat_hay_net, eat_corner_feeder. The 5 poses taken from real frames for the natural mode
  (graze_stride, head_low, stride_stand, over_front, over_front_turn) join the general sampler. Standing group: 12 → 22 poses, eating: 3 → 6.
  Acceptance rate is 69–82 % per base, apart from graze_stride 31 % and stride_stand 45 %. `poses2/render_rig.py library out.png group:stand`
  renders a chosen subset.
- **Less noise** (`cctv_degrade.py`, `lighting.py`).
  - Colour noise σ is 2.5–7.5 (it was 3.5–9) and IR σ is 0.15–0.8 (it was 0.2–1.0).
  - The sensor full-well `nf` is scaled ×1.3–2.2, so there is less gain noise in the dark.
  - 18 % of cameras are "clean": nf ×3–5, stronger ISP denoise, σ 0.6–2.2, mild sharpening, JPEG 88–96. Meta: `cctv.clean`.
  - The `edge_very_dark` light preset drops from 5 % to 2 % of frames (it was almost pure noise).
- **Video-like series**: `series.py` ids 6 (day, walks then eats) and 7 (night IR, stands, looks at the flank, paws), CCTV camera, stall 26,
  20 frames at 5 fps. Run with `--cctv 1 --series 6,7`.

## Version 0.9: CCTV camera profile, behaviour quotas, held-out validation, provenance (2026-12-12)

Driven by research/00_SUMMARY.md sections 5 and 8 (synthetic geometry and degradation did not match the real stall CCTV). Default behaviour without
the new flags is unchanged, except the random streams (see "Seeds"), so the same seed gives different frames than 0.8: always record the commit
(now automatic, env_<seed>.json).

**Run (training data):**
```bash
.venv/bin/python src/make_plan.py out/v09_plans 1000 9 --profile cctv --chunk 100
NOCTA_KEEP_LIN=0 .venv/bin/python src/gen.py out/v09/chunk_01 100 901 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --plan out/v09_plans/plan_01.json
.venv/bin/python scripts/tools/geom_stats.py out/v09/chunk_01 --fig out/v09_geom.png      # box size / position vs real labels
.venv/bin/python scripts/tools/degrade_stats.py out/v09/chunk_01 --real real/images/val     # E5 image statistics vs real
```
`--cctv 1` switches the whole profile on for unplanned runs; a `--profile cctv` plan carries `profile: cctv` per entry, so `--cctv` is optional there.
`--dry 1` builds scene, horse and labels without rendering (~6 s/frame instead of ~40): use it to check geometry before a long render.

**CCTV camera (`--cctv 1` / plan `profile: cctv`).**
- New lens model `cctv` (`nocta_synth.cctv_lens`, `make_camera(model="cctv")`): r = f[(1-a) tan(theta) + a theta], horizontal FOV 90-125 deg,
  barrel a 0.35-0.85 (corner "TV distortion" ~10-45 %), rendered by Cycles `FISHEYE_LENS_POLYNOMIAL` with theta(r) fitted as a 4th-order polynomial;
  `project()` inverts the same polynomial, so labels match the render: `calib.py` all lenses max 0.39 px (cctv 0.35 px, 432 points).
  calib.py also no longer counts two blobs closer than its centroid window (that was a test artefact, not a lens error).
- Camera pose `Stall.cctv_pose`: corner (45 %) or above a wall (front 40 / side 35 / back 25 %), 0.05-0.25 m inside the wall line, height 2.5-3.5 m
  (under the ceiling), aimed at a floor point around the stall centre (never at the horse), roll N(0, 2 deg). The horse is placed independently,
  so it can be small, at the far wall or cut by the frame edge. refstall (stall 26) keeps its real mounts with the cctv lens.
- Fisheye circle only in 8 % of the frames (plan `lens: fisheye`), aspect 16:9 75 % / 4:3 25 %. `make_camera(roll_deg=...)` for all lenses.
- Light: `lighting.CCTV_SHARES` / `CCTV_WEIGHTS`: night 50 % of which IR presets 84 % -> IR night ~42 % of frames (real data ~50 % night).
- Camera output: new `cctv_degrade.py` replaces `lighting.finish()` for the profile, calibrated on the E5 table (real colour CCTV is sharper,
  noisier, more saturated and less blocky than v1; real IR is smooth and blockier): stronger saturation and little ISP smoothing in develop() for
  colour, strong denoise for IR; fine sensor-like noise after the ISP, in-camera unsharp-mask sharpening, ONE compression pass (JPEG q 70-93 colour,
  55-85 IR; optional H.264 via ffmpeg), OSD date/time + camera name in 4 layouts; stored at q 95 so storing adds no second blocking.
  `cctv_degrade.augment(img, rng)` is the same stage as an online augmentation for a training dataloader (numpy/cv2/PIL only).
  `NOCTA_KEEP_LIN=1` keeps the linear render + camera parameters; `degrade_stats.py --redevelop` re-develops them with the current ranges.

**Poses and behaviour.**
- `behaviour.py`: classes feeding / resting / lying / moving / unstable / other, mapping of every base pose and clip (our reading of Martin-Cirera 2024).
  Every still and every clip / series frame now carries `behaviour` (and `lying_sub` sternal/lateral for stills) in the meta file.
- 6 new base poses, group `unstable` (not drawn by the unplanned sampler): point_front, rocked_back, shift_hind, step_in_place, camped_under,
  look_flank_shift. Sampler reject rate (self-intersection) 24-33 % like the existing poses (stand_rest_hind 30 %), camped_under 64 % (the sampler retries).
- `make_plan --profile cctv`: quotas feeding 25 / resting 22 / lying 20 (lateral 30 % of lying) / moving 10 / unstable 15 / other 8 %;
  25 % of the frames are snapshots of a clip of the same class (`--clip-share`). Rolling only via the roll clip.
- Fixed `gen.py:63`: with `--plan` every entry had a base pose, so clips were never used (v1: all 1000 frames `src=poses2`). Plans can now name `clip`.

**Held-out synthetic validation.** `--profile cctv` plans have `split`: train 85 %, val_iid 5 % (training distribution), val_ood 10 %.
Stall templates 4, 9, 13, 18, 23, light presets day_aisle_door, art_mixed_day_lamp, twilight_dusk_blue and coats brown, grey_flea, roan_red occur
only in val_ood (each val_ood frame has 1-3 of these factors, half of them all three; asserted in make_plan). The split is in every meta entry.
Coats are flattened (equal share) in training, patterns 60 % none / 8 % each.

**Seeds.** All random streams come from `RNG(stream, k)` = random.Random("noctalo:<seed>:<stream>:<k>") (sha512 string seeding). 0.8 used
seed*1000+tries, seed*31+i, ... which overlap between neighbouring seeds (seed 1 try 1001 = seed 2 try 1; gen.py:418).

**Provenance.** `provenance.py`: every gen.py run writes `env_<seed>.json` (git sha, branch, dirty flag + diff hash, untracked count, argv,
Python / bpy / numpy / opencv / pillow / ultralytics / torch versions, Blender and Cycles devices) and `env_<seed>.diff` if the tree is dirty.

**Trial batch (2026-12-12, Mac M4, out/v09_trial, 64 frames, plan out/v09_plans seed 9, 12.5-13.3 s per frame incl. ~3 rejected tries).**
Clips are now used (14 of 64 stills are clip snapshots), IR night 45 %, every behaviour class present.
| set | box area p10 / p50 / p90 | centre y p50 | touches edge |
|---|---|---|---|
| real, all 76 | 0.050 / 0.118 / 0.221 | 0.46 | 0 % |
| real day / night | 0.051 / 0.170 (medians) | 0.33 / 0.61 | 0 % |
| v1 synthetic val (E5) | 0.058 / - / 0.389 (mean 0.186) | 0.56 | 27 % |
| v0.9 dry run, 64 | 0.071 / 0.106 / 0.203 | 0.47 | 14 % |
| v0.9 rendered, 64 | 0.06-0.08 / 0.16-0.19 / 0.31 | 0.48 | 19-25 % |
Image statistics after re-develop with the final ranges (medians): colour sat 76-81 / Laplacian 7.2-8.0k / noise 11-13 / blockiness 1.01
(real day 71 / 8.5k / 12.8 / 1.05); IR Laplacian 0.8-1.0k / noise 1.4-1.5 / blockiness 1.25-1.28 (real night 1.35k / 1.35 / 1.30).
Open: synthetic horses are still ~1.5x larger than the real median and the small-horse tail is short (real day p50 0.051); IR slightly softer than real.
The sheets in out/v09_trial/review/*_overlay.jpg were rendered with the first ranges (saturation too high, ~90); redeveloped_final_params.jpg shows the final ones.

**Tools.** `scripts/pack_v09.py` (pack chunks by split, data.yaml, provenance/), `scripts/tools/geom_stats.py` (box area / centre / edge contact vs real labels, by split, lens, day/night), `scripts/tools/degrade_stats.py`
(E5 statistics vs real, with re-develop).

## Версия 0.8: шерсть (задача 4)

Всё в `fur.py`; `coats.py` и `nocta_synth.py` вызывают его. Тело лошади — **шейдер и карты, без частиц**; пряди (кривые Curves, ленты) только для гривы, хвоста, чёлки и щёток над копытом.
- **Карты** (`assets/fur_maps/`, запекаются в UV модели за ~5 с и кэшируются): направление роста (поле в координатах покоя и угол к UV-касательной, поэтому блеск следует за кожей в любой позе), длина шерсти (морда, лицо, ноги короткие; живот, пах, венчик, щётка длинные), рельеф (мышцы, вены, сухожилия, складки у суставов, рёбра), зоны пота, зоны тонкой кожи.
- **Шейдер:** анизотропный блеск поперёк волоса (физический знак), бархатный край (sheen), подповерхностный свет на ушах и ноздрях, микрорельеф шерсти, вытянутый вдоль роста.
- **Состояния** (`look["state"]`, случайно, доли в `coats.PARAMS["state_shares"]`): чистая блестящая, матовая, пыль и грязь снизу, опилки, мокрая от пота (шея, пах, бок), зимняя густая. Свой генератор случайных чисел: старые кадры по seed не меняются.
- **Пряди:** `fur.Hair`, привязаны к костям корневой вершины; в клипах отстают от движения (`pose_horse_rig(prev=поза на 0,1 с раньше)`). Переключатель `NOCTA_HAIR=particles` возвращает старые частицы. Объектив: `NOCTA_LENS=wide|fisheye`, `--light` теперь работает и в старом пути сцены.
- **Глаза:** тёмная радужка, горизонтальный зрачок, влажная роговица; в ИК светятся. **Копыта:** рог с кольцами роста, блеск, грязь снизу.
- **Проверки:** `check_hair_bbox.py` (бокс с прядями и без, против пикселей), `fur_sheet.py` (листы состояний), `task4_render.py` (крупные планы).

## Версия 0.7: 25 шаблонов денника (`stalls.py`)

**Запуск.** `python gen.py <папка> <кадров> <seed> --features all,stalls [--stall-share 0.5] [--stall-preset N|all] [--light <режим>]`. `all` без `stalls` работает как в 0.6 (квадратный денник, старые кадры воспроизводятся). Доля кадров из шаблонов: `--stall-share` (по умолчанию 0,5); `--stall-preset N` фиксирует шаблон, `all` идёт по кругу 1..25 (для листов); `--light` задаёт режим света. Шаблоны требуют блоков `cams,horses,light`. `python stalltest.py [номера]` собирает шаблоны без рендера (секунды), `python stall_sheet.py <папка> <префикс>` строит лист по одному кадру на шаблон.

**Шаблон** — словарь в `PRESETS`: пара чисел (lo, hi) выбирается заново для каждого кадра, список — случайный выбор, `W([...])` — выбор с весами. Размеры 3,0–4,5 × 3,0–5,0 м, потолок 2,5–4,0 м. Форма: прямоугольник, срезанный угол, ниша под кормушку, скошенная стена. Каждая стена своего типа: сплошная (доски, бетон, кирпич, штукатурка, металл), низ из материала и решётка сверху (высота перехода 0,7–1,9 м, шаг прутьев 5–16 см), сетка, брезент, жерди, без стены. Дверь распашная или откатная (сплошная, с решёткой, верх открыт, сетка), проём наружу, окно. Потолок: плоский, балки, металлический профиль, кровля навеса, брезент; лампы (трубка, лампа в сетке, подвесной светильник) и макеты камер на нём. Пол: 12 подстилок (добавлены гранулы, земля, гравий, трава), толщина 0–6 см. Проход, соседние денники за решёткой, вещи в проходе.

| № | Название | № | Название |
|---|---|---|---|
| 1 | aisle_box_bars | 14 | summer_shelter_open_front |
| 2 | aisle_box_solid_planks | 15 | summer_shelter_rails |
| 3 | aisle_box_beams_concrete | 16 | portable_tarp_walls |
| 4 | aisle_box_metal_panels | 17 | portable_metal_and_tarp |
| 5 | aisle_box_welded_mesh | 18 | window_out_barred |
| 6 | aisle_box_brick_sliding | 19 | window_out_large |
| 7 | aisle_box_low_rail_wide_bars | 20 | corner_end_stall |
| 8 | dutch_door_open_top | 21 | corner_cut_chamfer |
| 9 | dutch_door_window_out | 22 | feeder_niche |
| 10 | double_wide_bars | 23 | skewed_side_wall |
| 11 | double_brick_sliding | 24 | concrete_rubber_metal_roof |
| 12 | paddock_exit_back | 25 | old_barn_worn_mixed |
| 13 | paddock_exit_gate | | |

**Камера** ставится по правилам раздела 7 спецификации (над центром, в углу, на боковой стене; высота, наклон), но не выше потолка шаблона. **Лошадь** должна целиком лежать в многоугольнике денника с отступом 0,2 м, зона денника строится по его контуру. **Meta:** `stall_preset`, `stall_name`, `stall_group` в каждом кадре и `scene.stall` (размер, высота, форма, типы и высоты стен, дверь, окно, потолок, пол, толщина подстилки, загрязнение, число соседей), у старых кадров `preset=0`. Дополнительно `render_s` (время основного рендера) и `frame_s` (время на принятый кадр с отбракованными попытками). В режиме шаблонов `day_window` без окна под потолком заменяется на `day_diffuse` (`mode_requested` в meta), автоэкспозиция опускается до −3,5 (в старом пути по-прежнему −1,5).

**Проверки** (`out/t1`): 50 кадров, по 2 на шаблон, seed 21: формат 50 из 50, v=2 вне зоны 0, бокс 0,62 / 1,9 / 8,3 px, видимость против маркеров 971 из 1031 (94,2%). Время: основной рендер 1,78 с (старый путь) и 1,80 с (шаблоны); кадр с повторами 6,5 и 7,5 с (отбраковка 3,0 и 4,3 попытки на кадр).

## Версия 0.6: разнообразие сцен

**Запуск.** `python gen.py <папка> <кадров> <seed> --features cams,tex,interior,horses,light` (или `all`, по умолчанию; `none` даёт поведение 0.5). Блоки включаются по отдельности, поэтому результат каждого пункта можно получить и проверить отдельно. `light` требует `interior` (окно и потолок строятся там). Всё новое лежит в `variety.py`; в `nocta_synth.py` изменены `make_camera`, `project`, `make_stall`, позировка лошади (неравномерный масштаб) и маркерный проход (экспозиция 0). Размер кадра теперь переменный: `ns.set_resolution(w, h)`, `check_labels.py` читает его из маски. Расширены файлы meta: в каждом кадре `camera` (установка, объектив, соотношение сторон), `scene` (стены, пол, интерьер, свет, лошадь), `size`. Просмотр: `sheet.py <папка> <префикс> [n] [колонки] [ключи]` (контактные листы чистых кадров и overlay с подбором разных значений), `mattest.py`, `horsetest.py` (превью материалов и лошадей), `compare_real.py` (сравнение с настоящими кадрами).

**1. Камеры.** Установка: над центром (2,6–3,5 м, наклон 3–20°), в углу под потолком (2,4–3,2 м, взгляд по диагонали вниз), на боковой стене (2,2–3,5 м, взгляд через денник). Объективы: «рыбий глаз» equisolid (f 2,0–3,0 мм) и обычный широкоугольный rectilinear с горизонтальным углом 90–120°. Кадр 4:3 (640×480) или 16:9 (640×360). `project()` выбирает формулу по `cam["lens_model"]`: equisolid r = 2f·sin(θ/2), rectilinear r = f·tan θ. `calib.py` проверяет каждый объектив отдельно на 3 установках и двух соотношениях сторон (для широкого угла 90° и 120°), допуск 0,5 px.

**2. Текстуры.** Процедурные материалы из узлов шейдера (шум, Вороного, волны, кирпич), файлов и лицензий нет. Стены (9): доски, выветренные доски, фанера, бетон, кирпич (иногда побелка), гофрированный металл, крашеные доски с облупившейся краской, штукатурка со сколами, низ из досок и верх из штукатурки. Полы (6): опилки, солома, сено, резиновые маты, солома с опилками, сено с соломой. Загрязнения: потемнение у пола, потёки, потёртости; на полу влажные и загрязнённые пятна, тёмные включения. Координаты узоров мировые (в метрах), поэтому масштаб одинаков на всех стенах.

**3. Интерьер.** Здание вокруг денника (стены из тех же материалов, окно с рамой и перекладинами, потолок при включённом `light`), дверь денника (сплошная или с решёткой, раздвижная), автопоилка с трубой, сетка с сеном, куча сена, навоз, попона на стене, недоуздок на крюке, вёдра четырёх форм (ведро, низкая ёмкость, ведро на стене, кормушка на стене). Каждый предмет появляется со своей вероятностью. Предметы на полу не ставятся на место лошади (по ключевым точкам в кадрах, по зоне в 1,7 м в клипах). Отступ лошади от стены 0,2 м вместо 0,05.

**4. Лошади.** В `assets` одна модель (`horse-rigged.blend`), поэтому разнообразие дают параметры, а не модели. Телосложение: пони, лёгкая, тёплокровная, тяжеловоз (масштаб 0,78–1,16 и неравномерные множители по ширине, длине, высоте). Масти: 6 прежних и 6 новых (соловая, буланая, рыже-коричневая, кремелло, тёмно-серая, чубарая), узоры: чалая, пегая, в яблоках. Отметины: звезда, лента, лысина, проточина, «пятачок», белая морда; носки, полупаствы и «чулки» на каждой ноге отдельно. Длина гривы 0,35–1,6 и хвоста 0,6–1,25 от исходной. Попоны: полная, с шеей, крупная накидка на круп, на спину; цвета и узор (сплошная, с окантовкой, полосы, клетка). Отметины и узоры рисуются в координатах покоя модели, поэтому остаются на шкуре в любой позе. Попона по-прежнему материал на коже корпуса, без объёма.

**5. Свет.** Режимы: день с окном (солнце через окно, мягкая подсветка от неба), день без окна (рассеянный свет через крышу, окно закрыто), искусственный свет (лампа накаливания или люминесцентные трубки), сумерки (низкое оранжевое солнце в окне, слабая лампа), ночь с ИК-подсветкой (слабая, средняя, сильная: 60–1100 Вт, чёрно-белый кадр). Автоэкспозиция как у камеры: быстрый предварительный рендер, экспозиция от −1,5 до +3,5 ступени; в тёмных кадрах шум сильнее.

**Проверки версии 0.6** (по 30 кадров на пункт, блоки включались накопительно; `check_labels.py`, `check_vis.py`, `calib.py`).

| Пункт | Папка | Формат | v=2 вне зоны | Бокс: среднее / 95% / макс., px | Видимость против маркеров |
|---|---|---|---|---|---|
| 1 камеры | `out/stage1` | 30 из 30 | 0 | 0,60 / 1,8 / 4,8 | 611 из 646 (94,6%) |
| 2 текстуры | `out/stage2` | 30 из 30 | 0 | 0,69 / 3,2 / 5,0 | 595 из 625 (95,2%) |
| 3 интерьер | `out/stage3` | 30 из 30 | 0 | 0,55 / 1,9 / 7,1 | 596 из 629 (94,8%) |
| 4 лошади | `out/stage4` | 30 из 30 | 0 | 0,72 / 2,5 / 7,4 | 568 из 605 (93,9%) |
| 5 свет | `out/stage5` | 30 из 30 | 0 | 0,51 / 1,9 / 3,2 | 568 из 600 (94,7%) |
| клипы, все блоки | `out/clip_test` | 24 из 24, 2 клипа согласованы | 0 | 0,36 / 0,9 / 1,0 | 518 из 526 (98,5%) |

- **Проекция.** `calib.py`, 12 комбинаций (объектив × соотношение сторон × установка, для широкого угла 90° и 120°): «рыбий глаз» 138 точек, максимум 0,37 px, среднее 0,15 px; широкоугольный 281 точка, максимум 0,44 px, среднее 0,13 px. Допуск 0,5 px.
- **Видимость.** Совпадение 93,9–95,2% против 95,6–96,4% в 0.4–0.5: новые ракурсы (сбоку и низко) и предметы в кадре добавляют спорных точек. Хуже всех `neck`: 67,9% в пункте 3 (9 ложных «закрыта» из 28), 72,4% в пункте 1; точка у загривка помечается закрытой, а маркер при боковом взгляде виден. Уши, нос и `withers` 82–92%.
- **Бокс.** Расхождение всегда считается по пикселям (ложная метка бокса исключена, в разметку идёт пиксельный бокс). Выброс 70,9 px в одном тестовом кадре, где человек стоит у головы лежащей лошади (бокс по вершинам захватывает голову), в 30-кадровых прогонах не повторился: максимум 7,4 px.
- **Состав отбора.** Кадры отбраковываются, если лошадь выходит за стены или видно меньше 3 точек, и это смещает выборку: в пункте 4 из 30 кадров пони 16, лёгких 7, тёплокровных 7, тяжеловозов 0 (им тесно в деннике с отступом 0,2 м); в пункте 5 день с окном 10, искусственный свет 10, ночь 6, день без окна 2, сумерки 2. Для равного состава нужно прогонять больше кадров и отбирать по `meta`, либо увеличить размер денника.

**7. Сближение с реальными кадрами (`real_samples`, 4 кадра).** Сравнение делалось по необработанным кадрам (`raw/train`), потому что `images/train` закрашен серым вне зоны денника намеренно. Сделано: (а) окружение: соседние денники за 70% стен (свой пол, дальняя и боковые перегородки с решёткой, иначе сплошные), коридор с бетонным полом за остальными; пол денника кончается у стен (`floor_extra`); (б) тип денника: деревянная нижняя часть и металлическая решётка выше (шаг 6,5–11 см, высота 0,85–1,15 м, толщина, цвет, верхняя и нижняя рейки, иногда средняя) через `ns.bar_panel`; (в) подстилка: стружка и стружка с сеном (веса 3,0 и 2,5), мелкие хлопья из растянутых ячеек Вороного; (г) шум: яркостный и цветовой, 3,5–11 при каждой экспозиции, мягкая размывка, резкость (в половине кадров), собственный JPEG камеры (q 35–75) перед нашим, сдвиг насыщенности и баланса белого, кривая контраста и уровень чёрного. Параметры берутся из диапазонов, а не подгоняются под одну камеру; (д) ИК-ночь: яркое пятно подсветки, виньетка, густая дымка, до 5 бликов снизу; (е) лошадь: блеск (Coat), рельеф мышц и мелкая шерстяная зернь, неравномерная шероховатость; параметр `sheen` 0–1 на лошадь.
Прогон 30 кадров (`out/stage6`, seed 26): формат 30/30, v=2 вне зоны 0, бокс 0,69 / 2,6 / 6,4 px, видимость против маркеров 93,2%. Клипы со всеми блоками (`out/clip6`, 2 клипа, 54 кадра): формат и согласованность 54/54 и 2/2, бокс 0,38 / 1,1 / 1,9 px, видимость 94,1%. `calib.py`: 0,37 px («рыбий глаз»), 0,44 px (широкий угол).

## Версия 0.4: риггованная лошадь

**Запуск.** `python gen.py <папка> <кадров> <seed> [rig|procedural]`. Модель лошади: четвёртый аргумент, переменная `NOCTA_HORSE` или параметр `model=` у `make_horse`; по умолчанию `rig`. Устройство рендера: `NOCTA_DEVICE=GPU|CPU` (по умолчанию GPU, Metal). `CHECK_BBOX=1` и `CHECK_VIS=1` включают проверки бокса и видимости, `check_vis.py <папка>` печатает таблицу видимости. Нужны `pip install bpy pillow numpy` и файл `assets/horse-rigged.blend`.

**Модель.** Риг Rigify, 456 костей (80 деформирующих), список в `out/rig/bones.txt`. Ноги переключены на FK. Грива и хвост — волосы-частицы; шерсть тела и ресницы выключены (`NOCTA_FUR=1` включает). Подразделение меша выключено, чтобы рендер и разметка считались по одной и той же геометрии. Масть — однотонная заливка поверх рисунка исходной текстуры; попона — материал на коже корпуса.

**Точки.** Плечо, запястье, коленный и скакательный суставы — центры суставов по костям. Глаза, нос, затылок, холка, круп, основание хвоста, кончики ушей, копыта (перёд венчика) привязаны к коже и следуют за позой. Конец хвоста — медиана концов самых длинных прядей. Картинки: `out/rig/keypoints_*.jpg`.

**Видимость.**
- Сустав: на меше есть группа вершин `kp_<имя>` — кожа вокруг сустава. v=2, если камера видит не меньше 20% группы (примерно половина кольца всегда отвёрнута).
- Точка на коже: v=2, если камера видит не меньше 20% полусферы радиусом 1,5 см над кожей в этой точке. Группа 4 см с порогом 30% давала 91–92% совпадения с маркерами: она помечала закрытыми точки на контуре (перёд копыта, круп сбоку), которые на кадре видны.
- Волосы лучами не ловятся, поэтому учитываются отдельно: точка закрыта, если перед ней в окрестности 3×3 пикселя проходит не меньше 3 прядей.
- Точка в закрашенной области зоны получает v=1, как и раньше.

**Бокс.** Берётся из пикселей (альфа-проход, пиксель считается при покрытии больше половины), потому что у модели есть волосы. Бокс по вершинам и выборке прядей считается для сверки и пишется в meta как `box_diff_px`.

**Проверки на 30 кадрах (`proto4`, seed 4).**
- Проекция (`calib.py`, GPU): 20 точек, максимум 0,28 px, среднее 0,17 px.
- Формат: 30 файлов по 71 числу, координаты в 0–1; все 392 точки с v=2 лежат внутри зоны.
- Бокс по вершинам и прядям против попиксельного: в среднем 0,6 px, 95% сторон в пределах 2,0 px, максимум 5,6 px (волосы).
- Видимость против маркеров: совпало 610 из 633 (96,4%), ложных «видна» 10, ложных «закрыта» 13. На контрольных 30 кадрах с другим seed (`out/val11`, пороги по нему не подбирались): 607 из 635 (95,6%), бокс в среднем 0,5 px, максимум 6,5 px.
- Скорость: около 4 с на кадр на GPU (M4), включая отбракованные попытки и альфа-проход.

**Как устроена проверка маркерами.** Второй рендер кадра в 4-кратном размере: в каждой точке светящаяся сфера своего цвета (на коже радиус 1,5 см с центром на коже; в суставе — сфера, чуть выступающая из кожи), всё остальное чёрное и закрывает маркеры. Третий рендер — одни маркеры, как эталон площади. Маркер считается видимым, если видно не меньше 4 px и не меньше 5% его площади без заслонения.

**Ограничения 0.4.**
- Позы заданы вручную: в «ест» нос опускается до 25–40 см от пола; в «на груди» сложенные ноги частично уходят под пол.
- Волосы жёстко следуют за кожей и не падают под весом; в позе «на груди» хвост вытянут назад прямой полосой.
- У хвоста в рендере есть отдельные торчащие пряди, которых нет в данных о прядях; из-за них расхождение бокса на стороне хвоста доходит до 5–7 px.
- Остаточные расхождения видимости — частично видимые точки (затылок и холка под гривой, нос, уши, копыта на контуре).

## Клипы: позы и действия во времени

**Запуск.** `python gen.py <папка> <клипов> <seed> --clip <имя|all> [--fps 10]`. Клип — последовательность кадров одной сцены (тот же денник, камера, свет, лошадь) с заданной частотой, по умолчанию 10 кадров/с. Разметка пишется на каждый кадр, как у отдельных кадров. На клип пишется `clips/<id>.json`: поза (`posture`), действия (`actions`), частота, длительность, список кадров. Покадровые сведения — в `meta_clips_<seed>.json`. Клипы работают только с риггованной лошадью.

**Действия (раздел 6 спецификации).**

| Клип | Поза | Действия | Источник | Длительность |
|---|---|---|---|---|
| `stand` | standing | — | ключевые кадры | 3,0 с |
| `eat` | standing | eating | ключевые кадры | 4,0 с |
| `drink` | standing | drinking | ключевые кадры | 4,0 с |
| `walk` | standing | walking | анимация модели (шаг, один цикл, IK) | 1,7 с |
| `lie_down` | transition | — | ключевые кадры | 3,5 с |
| `lying_sternal` | lying_sternal | — | ключевые кадры | 4,0 с |
| `lying_lateral` | lying_lateral | — | ключевые кадры | 4,0 с |
| `roll` | lying_lateral | rolling | ключевые кадры | 4,5 с |
| `get_up` | transition | — | ключевые кадры | 3,5 с |
| `head_shake` | standing | head_shaking | анимация модели | 1,4 с |
| `tail_swish` | standing | tail_swishing | анимация модели (три взмаха) | 1,25 с |
| `paw` | standing | pawing | ключевые кадры | 3,0 с |
| `kick` | standing | kicking | ключевые кадры | 1,6 с |
| `flank_watch` | standing | flank_watching | ключевые кадры | 3,5 с |

В модели есть ещё рысь, кентер, галоп и три взмаха головой; они загружаются, но в клипы не включены. Картинки по 6 кадров каждого действия: `out/clips/<клип>.jpg`, все вместе — `out/clips/all_actions.jpg`.

**Как устроено.** Поза — словарь «контрол → углы» (`pose_dict`, `apply_pose`), клип — ключевые позы во времени с плавной интерполяцией (`key_pose`) или анимация модели поверх позы (`apply_action`). Лошадь собирается один раз на клип (`build_horse_rig`) и переставляется по кадрам (`pose_horse_rig`). Клип отбрасывается целиком и генерируется заново, если хотя бы в одном кадре лошадь выходит за стены или не проходит правило «не меньше 3 видимых точек и бокс от 24 px».

**Проверки на кадрах клипов (`clips1`: 14 клипов, по одному на действие, 5 кадров/с, 229 кадров).** `check_labels.py clips1` и `check_vis.py clips1`.
- Формат: 229 файлов по 71 числу, координаты в 0–1; все 3045 точек с v=2 внутри зоны; все 14 файлов клипов согласованы с кадрами.
- Бокс по вершинам и прядям против попиксельного: в среднем 0,7 px, 95% сторон в пределах 2,2 px, максимум 11,4 px (хвост в клипе `get_up`).
- Видимость против маркеров: 4694 из 4902 (95,8%); по клипам от 90,9% (`drink`) до 100% (`tail_swish`). Кадры одного клипа похожи, поэтому одна спорная точка повторяется во многих кадрах: 66 из 103 ложных «видна» — правый коленный сустав.
- Скорость: около 3,5 с на кадр клипа без проверок.

**Ограничения клипов.**
- Движения по ключевым кадрам грубые: шея поворачивается как жёсткий рычаг (`flank_watch`), ноги в `lie_down` и `get_up` на части кадров отрываются от пола или уходят под него.
- `drink` и `eat` не привязаны к ведру и кормушке в сцене.
- У передних ног в IK отключён автонаклон пясти: в этой версии Blender он ломал позу; шаг без него выглядит правдоподобно, но отличается от авторского.
- `walk` проходит около 1,3 м, поэтому в деннике подходит не каждая начальная позиция (лишние попытки отбрасываются).
- Метка позы одна на клип: у `lie_down` и `get_up` это `transition` на всём протяжении.

## Файлы

- `nocta_synth.py` — библиотека: сцена, денник, камера, лошадь, помехи, проекция, видимость, бокс, зона денника, запись YOLO pose.
- `gen.py` — генерация кадров: `python gen.py <папка> <сколько кадров> <seed>`. С переменной окружения `CHECK_BBOX=1` дополнительно считает попиксельный бокс и пишет расхождение в meta.
- `calib.py` — проверка проекции: светящиеся шарики в известных точках, сравнение расчёта с рендером.
- `check_vis.py` — таблица совпадения видимости с проходом маркеров.
- `check_labels.py` — проверки формата, зоны, бокса и целостности клипов для любой папки с кадрами.
- `clips1` — 14 клипов (229 кадров), по одному на действие.
- `assets/horse-rigged.blend` — риггованная модель лошади.
- `proto4` — 30 кадров с риггованной лошадью (та же структура, что у `proto3`, плюс `markers/`).
- `proto3/images/train` — 30 кадров с закрашенной областью вне зоны денника (это видит модель).
- `proto3/raw/train` — те же кадры до закрашивания.
- `proto3/masks/train` — маски зоны (белое: зона).
- `proto3/labels/train` — разметка YOLO pose, только лошадь целевого денника.
- `proto3/overlay` — кадры с наложенной разметкой (красный: v=2, синий: v=1, зелёный: бокс, пурпурный: граница зоны).
- `proto3/meta_03.json` — поза, день/ночь, помехи, число видимых точек и расхождение бокса по каждому кадру.

Запуск: `pip install bpy pillow numpy` (Python 3.13, проверено на bpy 5.2.3), отдельная установка Blender не нужна.

## Что проверено

- **Проекция.** Модель объектива equisolid: r = 2·f·sin(θ/2). На 20 контрольных точках расхождение расчёта с рендером Cycles не больше 0,28 px (в среднем 0,17 px).
- **Формат.** Все 30 файлов разметки: 71 число, координаты в 0–1, у точек с v=0 координаты `0 0`.
- **Зона.** Все 423 точки с v=2 лежат внутри зоны.
- **Бокс.** Бокс по вершинам против попиксельного (рендер альфа-канала лошади) на 30 кадрах: расхождение стороны в среднем 0,3 px, 95% сторон в пределах 0,7 px, максимум 1,6 px.
- **Наложение.** На просмотренных кадрах точки и боксы совпадают с лошадью; соседняя лошадь и человек не размечены и закрашены маской.
- **Скорость.** Около 14 с на кадр 640×480 на 2 ядрах CPU (включая отбракованные попытки).

Состав 30 кадров: 13 ночных, 8 с попоной, 19 с соседней лошадью, 10 с человеком, 15 с ведром и кормушкой, 14 с дымкой, 27 с наложениями; по 6 кадров на каждую из 5 поз.

## Как считается разметка

- **Точки:** мировые координаты сустава → проекция той же формулой, что и рендер.
- **Видимость суставов** (ноги, нос, хвост, уши): вокруг сустава лучами снаружи находится реальная кожа, затем к каждой найденной точке кожи пускается луч от камеры. v=2, если видно не меньше 25% точек (примерно половина всегда смотрит от камеры).
- **Видимость поверхностных точек** (глаза, затылок, плечи, холка, круп): один луч; v=2, если первое попадание в лошадь или её попону рядом с точкой.
- **Зона:** точка, попавшая в закрашенную область, получает v=1.
- **Бокс:** по видимым вершинам всех частей лошади (шкура, грива, хвост, копыта, попона) внутри зоны.
- **Отбраковка:** кадр пропускается, если видимых точек меньше 3, бокс меньше 24 px или лошадь выходит за стены.

## Что случайно меняется

Размер денника, тип стен, цвет стен и подстилки, положение, высота и наклон камеры, фокусное расстояние (2,0–3,0 мм), день или ночь (ИК, ч/б), поза, положение, поворот, размер и масть лошади (6 мастей), высота головы, попона (30%), соседняя лошадь (60%), человек внутри или снаружи (30%), ведро и кормушка (70%), дымка и засветка, шум, размытие, наложения (80%), степень сжатия JPEG.

## Ограничения прототипа

- (0.6) Сравнения с настоящими кадрами нет: папки `real_samples` в проекте не было. `compare_real.py` считает яркость, контраст, резкость, шум, насыщенность и долю серых кадров для двух папок.
- (0.6) Одна модель лошади (`assets/horse-rigged.blend`), разнообразие даёт параметризация; шерсти, мышц и настоящих копыт по-прежнему нет. Волосы на теле выключены.
- (0.6) Текстуры процедурные: крупные детали есть, мелкой фактуры дерева, соломы и шерсти нет; на кадре 640 px она почти не видна, но модель, обученная на таких кадрах, может подстроиться под «чистые» материалы.
- (0.6) Окно без стекла, потолок плоский, нет светильников в кадре, нет теней от решётки на лошади в ИК, дверь и решётка не провисают.
- (0.6) Автоэкспозиция подбирает яркость по быстрому предпросмотру; ночью с сильным ИК возможны пересветы в центре кадра.

- Лошадь всё ещё не фотореалистичная: нет шерсти, мышц, отметин на морде, настоящих копыт. Для обучения боевой модели нужна риггованная модель с текстурами.
- Позы заданы вручную, анимации и переходов нет.
- Зона режет голову и верх корпуса целевой лошади у дальней стены (в синтетике эти точки честно помечены v=1).
- Видимость сквозь прутья решётки считается по тем же лучам; отдельного правила «тело различимо между прутьями» нет.
- Человек и предметы упрощённые.

## Перенос на компьютер с GPU

Подробная пошаговая инструкция: `gpu-setup-guide.md` в проекте NOCTALO.

1. В `reset()` поменять `sc.cycles.device` на `'GPU'` и включить устройство в настройках Cycles.
2. Заменить `make_horse()` на загрузку риггованной модели. Функции разметки нужны: словарь `K` (имя точки → мировые координаты) и `INFO[name]` (части лошади, масштаб).
3. Заменить `make_person()` и `make_props()` на настоящие ассеты.
4. Остальное (`project`, `label_horse`, `zone_polygon`, `pixel_box`, `yolo_line`, `gen.py`) остаётся без изменений.
