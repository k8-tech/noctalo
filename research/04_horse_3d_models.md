# 04. 3D-модели лошадей разных пород и типов сложения для NOCTALO-22

Дата проверки: 2026-12-10. Все ссылки ниже открывались во время подготовки отчёта (WebFetch/WebSearch/GitHub), если не помечено «не проверено». Цены и лицензии меняются: перед покупкой перечитать страницу.

Ограничение этой сессии: общий лимит WebFetch (100 запросов в час на всех агентов) был исчерпан посреди работы, а сайты daz3d.com, cgtrader.com, sketchfab.com, gumroad, dataverse.harvard.edu из shell недоступны. Поэтому часть карточек (Reallusion, Truebones, Unity-ассеты, лицензия датасета PFERD) заполнена не полностью; такие места помечены «не проверено».

## 0. Коротко

- Сейчас в генераторе одна модель (`assets/horse-rigged.blend`), сложение меняется таблицей `BUILDS` в `src/variety.py`; пони, тяжеловозы и жеребята в режиме `--natural` не делаются (см. `horse_diversity_guide.md`, разд. 0 и 0.2).
- Лучший научный источник формы: **VAREN** (CVPR 2024). Модель формы обучена на ~4000 сканах 50 живых лошадей «от маленьких пони до крупных лошадей», разница в высоте больше 1,5 м. Бесплатна для некоммерческих исследований после регистрации. Плагина для Blender нет, импорт придётся писать самому (около 200 строк `bpy`).
- **hSMAL** (Li et al. 2021) совместим с SMAL, но выучен по 37 игрушечным фигуркам. Авторы VAREN показывают, что для реальных лошадей его формы не хватает. Полезен прежде всего тем, что в нём записан датасет движений **PFERD**.
- Из готовых ассетов для Blender по соотношению цены и разнообразия выделяются **Procedural Horse Collection** на Superhive ($9/$18: 23 породы, возраст от жеребёнка до старой лошади, strand hair, IK-риг; вышла около месяца назад и пока не проверена) и **Daz Horse 3** с пакетами пород (Arabian, Clydesdale, Shire, Suffolk, Pony, Foal, Donkey). Daz переносится в Blender через Diffeomorphic.
- Главный юридический риск: **TurboSquid** прямо запрещает использовать изображения с его моделями в «machine learning programs» без письменного разрешения. **CGTrader** с 15.05.2026 исключил обычные листинги из AI-обучения. Ограничения **Fab/Sketchfab** (NoAI) и **Daz** сформулированы для *генеративного* ИИ; pose/behaviour-модель к генеративным не относится, но это серая зона. Научные модели MPI (VAREN, hSMAL, SMAL) разрешены только для некоммерческих исследований и не допускают распространения самой модели.

---

## 1. Параметрические и исследовательские модели

### 1.1 VAREN (Zuffi et al., CVPR 2024)

| Параметр | Значение | Источник |
|---|---|---|
| Данные | ~4000 очищенных 3D-сканов, ~3,6 тыс. в обучении; 50 лошадей разных пород и размеров, «from small ponies to large horses», разница в высоте > 1,5 м | [paper CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zuffi_VAREN_Very_Accurate_and_Realistic_Equine_Network_CVPR_2024_paper.pdf) |
| Меш | две резолюции: 3 647 вершин (hSMAL+) и 13 873 вершины (VAREN high-res); первые 3 647 вершин high-res совпадают с low-res | там же |
| Скелет | 38 суставов без корня (к суставам hSMAL добавлены 2 лопатки); 76 мышц с позозависимыми деформациями (у головы, хвоста и копыт мышц нет) | там же |
| Форма | PCA по деформациям кожи + 6 дополнительных осей масштаба конечностей и хвоста; число PCA-компонент в статье не названо (не проверено) | там же |
| Грива | в изменения формы не входит («tied», исключена) | там же |
| Python | `pip install varen` (v1.1.3, 13.08.2025): `VAREN(model_path)`, `varen(body_pose=..., betas=...)`, API похож на SMPL-X; файлы `VAREN.pkl` и `varen.pth` скачиваются после регистрации | [PyPI varen](https://pypi.org/project/varen/) |
| Код обучения | [github.com/silviazuffi/varen](https://github.com/silviazuffi/varen); сайт и регистрация: [varen.is.tue.mpg.de](https://varen.is.tue.mpg.de/) | |
| Лицензия | MPI, только некоммерческие научные исследования, обучение и искусство; запрещены копирование и распространение модели, модификации для третьих лиц без письменного разрешения, обучение сетей «for commercial use»; обязательна ссылка на статью; право Германии | [license](https://varen.is.tue.mpg.de/license.html) |

**Что это значит для публикуемого датасета.** Отрендеренные кадры и разметку лицензия прямо не упоминает. Сами файлы модели и меши-производные выкладывать нельзя. Публикация рендеров в некоммерческом научном датасете, скорее всего, допустима, но в лицензии этого не сказано. Перед публикацией стоит написать лицензиару и получить письменное подтверждение. Адрес для коммерческих вопросов MPI PS указан на странице лицензии hSMAL: ps-license@tue.mpg.de.

**Последующие работы на VAREN:** **4DEquine** (Lyu et al., CVPR 2026; [arXiv 2603.10125](https://arxiv.org/abs/2603.10125), [постер CVPR](https://cvpr.thecvf.com/virtual/2026/poster/37830)) сделал синтетические наборы VarenPoser (движение) и VarenTex (внешний вид) на базе VAREN. Выпуск кода и данных в статье не обещан; страница проекта при проверке не открылась (не проверено).

### 1.2 hSMAL (Li et al., 2021)

- Статья: [arXiv 2106.10102](https://arxiv.org/abs/2106.10102). Шаблон, скелет и пространство форм выучены по **37 игрушечным лошадям** на базе SMAL.
- Код: [github.com/Celiali/hSMAL](https://github.com/Celiali/hSMAL) (основан на `smalst`). README: «100% compatible with the SMAL model».
- Модель лежит в папке Google Drive со [страницы проекта](https://sites.google.com/view/cv4horses/cv4horses), регистрации нет; там же сказано: «can be used only for non-commercial purposes».
- [Лицензия](https://sites.google.com/view/cv4horses/license): MPI, персональная, некоммерческие исследования, обучение и искусство. **Прямо запрещено военное использование и surveillance.** Запрещено распространение и модификация для третьих лиц без разрешения. Обязательна ссылка на hSMAL.
  - ⚠️ Запрет «surveillance» стоит обсудить с научным руководителем. Мониторинг благополучия лошадей камерами в денниках по смыслу не слежка за людьми, но формально это видеонаблюдение.
- Ограничения: около 1,5 тыс. вершин; по данным VAREN, на лошадях вне обучающей выборки hSMAL ошибается примерно вдвое сильнее (Chamfer 21,92 мм против 10,88 мм).
- **Dessie** (Li et al., ACCV 2024, [arXiv 2410.03438](https://arxiv.org/abs/2410.03438)) показывает рабочий пайплайн синтетики на hSMAL: формы сэмплируются из гауссианы в пространстве hSMAL, позы берутся из PFERD, 80 UV-текстур сделаны через TEXTure / Stable Diffusion, рендер в PyTorch3D. Сам датасет DessiePIPE в статье не выложен.

### 1.3 SMAL / SMAL+ и смежное

- SMAL (Zuffi et al. 2017): [smal.is.tue.mpg.de](https://smal.is.tue.mpg.de/). Модель четвероногих, в обучении есть фигурки лошадей. Лицензия MPI «PS:License 1.0» ([is.mpg.de/code/smal](https://is.mpg.de/code/smal); текст лицензии из-за защиты сайта не прочитан, не проверено).
- «SMAL+»: в литературе этим словом встречается hSMAL+ (3 647 вершин) из статьи VAREN. Он входит в VAREN как low-res и отдельно не нужен.
- Инструменты: [SMALify](https://github.com/benjiebob/SMALify) (подгонка SMAL под изображения), [SMALViewer](https://github.com/benjiebob/SMALViewer).
- Отдельной новой параметрической модели лошади за 2025–2026 годы не найдено. Работы 2026 года (4DEquine, а также модель козы SaanenGoat с [arXiv 2602.19896](https://arxiv.org/abs/2602.19896)) опираются на VAREN или SMAL.

### 1.4 Как завести VAREN или hSMAL в Blender

Готового аддона уровня [SMPL-X for Blender](https://ps.is.mpg.de/code/smpl-x-for-blender-and-unity) для лошадиных моделей нет; поиск ничего не нашёл. Вариант со своим скриптом (`src/varen_import.py`):

1. В обычном Python (не внутри Blender) загрузить модель (`varen` или `smal_torch.py` из hSMAL) и выгрузить в `.npz`: `v_template`, базис формы (`shapedirs`), `faces`, `J_regressor`, `kintree_table`/parents, `weights` (LBS). Имена полей взяты по аналогии с SMPL/SMAL и для VAREN не проверены; сверить с pkl.
2. В `bpy` создать меш из `v_template` и добавить **shape keys**: по одному на компоненту β (`v_template + k·shapedirs[:,:,i]`, диапазон ±3σ). Тогда породу задаёт набор значений shape key.
3. Вычислить суставы как `J_regressor @ v`, построить Armature по `kintree_table`, создать vertex groups из `weights`, добавить модификатор Armature.
4. Позозависимые и мышечные деформации VAREN в Blender не переносятся. Варианты: (а) отключить, `use_muscle_deformations=False`; (б) запечь нужную позу в Python и импортировать готовый меш как кадр. Вариант (б) подходит для статических кадров: генератор всё равно рендерит отдельные позы.
5. Перенести UV, гриву и хвост из текущего `horse-rigged.blend`. Самый простой путь: Surface Deform или Data Transfer с old-mesh на VAREN-mesh в позе покоя, затем перепривязать волосы. Есть ли у VAREN UV-развёртка, не проверено. Если нет, развёртку можно передать с текущей модели тем же Data Transfer.
6. Ключевые точки: 22 точки NOCTALO задать как индексы вершин или барицентрические координаты на VAREN-меше. Тогда разметка не зависит от породы.

### 1.5 Как получить породы из PCA формы

- **Простой вариант:** выбирать β из N(0, σ) и отбрасывать неправдоподобные формы. Распределение выборки будет повторять 50 лошадей VAREN: разнообразие есть, но доли пород не контролируются.
- **Управляемый вариант:** собрать опорные формы по породам и сэмплировать вокруг них.
  1. Для каждой группы (пони / Шетланд, верховая, тяжеловоз, жеребёнок) подобрать β по 2–3 боковым фото с известной высотой в холке: подгонка силуэта и опорных точек, как в SMALify. Другой путь: подогнать β к мешам Daz-пород (раздел 2.1), если лицензия Daz это разрешает; см. риски.
  2. Порода = центроид β плюс шум σ≈0,3–0,5 по старшим компонентам.
  3. Дополнительные 6 осей масштаба конечностей и хвоста (VAREN) позволяют отдельно задать длину ног: у Шетланда ноги короче, у чистокровной верховой длиннее.
- **Жеребёнок:** скорее всего, вне пространства форм VAREN (в статье жеребята не упомянуты, не проверено). Пропорции жеребёнка (длинные ноги, короткий корпус, большая голова) проще взять из Daz (морф Foal) или из готовой модели жеребёнка.
- **Проверка:** для каждой выборки считать высоту в холке, отношение длины корпуса к высоте и обхват, затем сравнивать с породными стандартами. Эти признаки нужно писать в `meta` кадра.

---

## 2. Коммерческие и бесплатные модели (по группам пород)

Обозначения: **R** = есть риг, **A** = есть анимации; ⚠️AI = в лицензии или на странице есть ограничение на AI/ML.

### 2.0 Сводка лицензий площадок

| Площадка | Что сказано про AI/ML | Источник |
|---|---|---|
| **TurboSquid** | «You may NOT use Imagery in machine learning programs without prior authorization from TurboSquid». Отдельно запрещён генеративный ИИ. Разрешение запрашивается по use@turbosquid.com. Лицензия действует с 16.03.2023. Imagery = любые рендеры. **Для датасета без разрешения нельзя.** | [turbosquid.com/licensing](https://www.turbosquid.com/licensing) |
| **CGTrader** | С **15.05.2026** обычные листинги не годятся для AI-обучения, только через enterprise-договор. У части моделей лицензия называется «Royalty Free License (no AI)». | [help.cgtrader.com](https://help.cgtrader.com/hc/en-us/articles/46191349842705-Can-my-models-still-be-licensed-for-AI-training) |
| **Fab (Epic)** | Тег NoAI: «must not be used for generative AI data collection». CC-BY несовместим с NoAI. По ответу Epic от 13.10.2026: NoAI-контент нельзя использовать в датасетах, при разработке и как training inputs **Generative AI Programs**. На карточках есть поле «Allows usage with AI: Yes/No». | [Fab docs](https://dev.epicgames.com/documentation/en-us/fab/licenses-and-pricing-in-fab), [форум UE](https://forums.unrealengine.com/t/noai-content-inputs-or-training-inputs/2838630) |
| **Sketchfab** | С 21.11.2023 NoAI ставится только на Standard-лицензию. На CC-моделях тег «may not be enforceable», действуют условия самой CC. Ограничение касается генеративного ИИ. | [Sketchfab blog](https://sketchfab.com/blogs/community/restricting-generative-ai-use-of-free-models) |
| **Daz 3D** | EULA исключает использование Content с ИИ, который «auto-generating new content», то есть генеративным. 2D-рендеры можно публиковать и продавать, если Content нельзя из них извлечь. Распространять сам Content нельзя. Daz продаёт собственные лицензированные AI-датасеты ([daz3d.com/ai-training-data](https://daz3d.com/ai-training-data)). | [daz3d.com/eula](https://www.daz3d.com/eula) |
| **Superhive (Blender Market)** | Лицензия зависит от товара: GPL, Royalty Free или CC. Архивная AI-политика (около декабря 2025): AI-лицензирование только opt-in через enterprise-сделки. В октябре 2026 на форуме шёл спор о новом opt-out. Право на ML-датасет обычной RF-лицензией явно не даётся; это мнение участника форума, не проверено. | [архив политики](https://web.archive.org/web/20251202090157/https://support.superhivemarket.com/article/311-superhive-market-ai-policy), [тред BlenderArtists](https://blenderartists.org/t/creators-starting-today-superhive-sells-your-products-to-ai/1656000) |
| **Poly Haven / Megascans** | У Poly Haven есть только [статуя лошади](https://polyhaven.com/a/horse_statue_01) (CC0), живых лошадей нет. Модели лошади в Megascans не найдены (не проверено). | |

Pose/behaviour-модель не генеративная, поэтому под формулировки Fab, Sketchfab и Daz буквально не подпадает. Но TurboSquid и CGTrader запрещают любое ML-использование. Для публикуемого датасета безопаснее всего ассеты под GPL, CC-BY или CC0, собственные модели, либо письменное разрешение продавца.

### 2.1 Универсальные «мульти-породные» решения

| Модель | Породы / типы | R/A | Полигоны, формат | Цена | Лицензия, AI | Ссылка |
|---|---|---|---|---|---|---|
| **Procedural Horse Collection: Rigged & Animated** (ZEG, Superhive) | 23 породы, в т.ч. Thoroughbred, Arabian, Friesian, Shire, Icelandic, Miniature; группы light / warmblood / draft / pony / wild. Высота, вес, сложение и возраст (от жеребёнка до старой лошади) регулируются. | R (IK-ноги с pole, позвоночник, шея, хвост, уши, челюсть) / A (11 клипов: 2 idle, grazing, walk, trot, canter, gallop, старт и стоп шага, повороты) | strand hair для гривы, хвоста, чёлки и щёток; Blender ≥4.2 (тест на 4.2, 4.5, 5.2), Cycles и EEVEE; число полигонов не указано | $9 Personal / $18 Commercial / $90 Studio | в карточке «GPL»; про AI ничего. Как GPL сочетается с платными тирами, неясно, нужно уточнить у продавца. Вышла около месяца назад, отзывов мало. | [superhive](https://superhivemarket.com/products/horse-generator-rigged-animated-horses-for-blender) |
| **Daz Horse 3** (SKU 88344) | пресеты Thoroughbred, American Standardbred, жеребец и кобыла; десятки морфов | R (Daz-риг: шея, торс, голова, уши, рот, хвост) / позы в отдельных пакетах | хвост, грива, уши и морда как hair-wearables; 9 карт до 8K; число полигонов не указано; формат DUF (Daz Studio) | $39,99 | Daz EULA: см. 2.0 | [daz3d](https://daz3d.com/catalog/product/view/id/88344-DAZ) |
| + **Phenotypes for Daz Horse 3** | Arabian, Donkey, Draft, Dwarf, Foal, Muscular, Pony, Slender, Massive | морфы | | $24,99 | Daz EULA | [daz3d](https://www.daz3d.com/phenotypes-for-daz-horse-3) |
| + **DA Ultimate Shape Pack for Horse 3 – Breeds** | Thoroughbred, Appaloosa, Arabian, Clydesdale, Foal, Pony, Shire, Suffolk; пресеты Add Foal и Add Old Age | морфы; нужен также DA Ultimate Morph Pack (цена не проверена) | | $24,99 | Daz EULA | [daz3d](https://www.daz3d.com/da-ultimate-shape-pack-for-horse-3--breeds) |

Daz → Blender: аддон [Diffeomorphic import_daz](https://bitbucket.org/Diffeomorphic/import_daz.git/wiki). Перенос Horse 3 с dForce-гривой обсуждается в [теме форума Daz](https://forum.daz3d.com/forums/discussion/638736/horse-3-and-dforce-hair-to-blender); качество переноса hair не проверено. Морфы переходят как shape keys, поэтому породу можно задавать прямо в `variety.py`.

### 2.2 Лёгкие и верховые (Thoroughbred, Arabian, Warmblood, Lusitano)

| Модель | R/A | Полигоны, формат | Цена | Лицензия, AI | Ссылка |
|---|---|---|---|---|---|
| Realistic Horse – Rigged & Animated (Feral Motion, Fab); около 1,45 м в холке | R (40 костей) / A 20: Idle, **Idle Graze**, Idle Alert, Walk, Trot, Canter, Gallop, **Lie Down, Lie Idle, Lie Idle Doze, Get Up**, Rear, Kick и др. + 9 additive look-поз | ~51k tris; FBX, GLB, USDZ, **Blender 4.5 source** | не отображена | **«Allows usage with AI: No»**; меш и базовая текстура **сгенерированы Meshy AI**, риг и анимации ручные ⚠️AI | [fab](https://www.fab.com/listings/5665864c-ce8b-4be3-977d-35359bc66e86) |
| Arabian Horse – Rigged and Animated (Wjumiawi, Fab) | R / A (список не дан) | FBX, GLB | не отображена | «Allows usage with AI: No» ⚠️AI | [fab](https://fab.com/listings/9c73cd53-349d-45a6-bd67-2b9c92bee0a6) |
| Brown Horse Animation (VFX Grace, Superhive) | R (IK/FK, stretch, челюсть, глаза, живот) / A 1 бег | ~189k полигонов (тело 62k); fur + complex hair в Blender 3.3–3.5 | $249 Individual / $747 Team | Royalty Free; AI-оговорки на странице нет (см. политику Superhive) | [superhive](https://superhivemarket.com/products/brown-horse-animation--vfx-grace) |
| Realistic Horse, Rigged and Animated (walkingbroccoli, Superhive) | R / A: walk, trot, gallop | динамическая грива и хвост + fur-map; Blender 2.9x; около 5 лет | $35 | «Creative Commons» (вариант не указан) | [superhive](https://superhivemarket.com/products/realistic-horse-rigged-and-animated) |
| Horse realistic demo (WildMesh 3D, Sketchfab) | R (анимации только в платной версии) | 82,4k tris; FBX, OBJ, .blend | бесплатно | **CC BY-NC 4.0**: можно в некоммерческом датасете с атрибуцией | [sketchfab](https://sketchfab.com/3d-models/horse-realistic-3d-model-demo-free-65d6a70a6721495f938c93e80a5998e4) |
| 3D Horses Rigged Fur (Massimo Righi, TurboSquid), 4 масти | R | 15,1k quad-полигонов; **только Maya** .mb/.ma | $299 | TurboSquid ⚠️AI (ML запрещено без разрешения) | [turbosquid](https://www.turbosquid.com/fr/3d-models/3d-horses-rigged-fur/914347) |
| Horse Pack 6 breeds: Jorvik Pony, Haflinger, North Swedish, **Trakehner, Lusitano, Morgan** (CGTrader) | R / A | low poly; FBX, Unity | $199 | «Royalty Free License (**no AI**)» ⚠️AI | [cgtrader](https://www.cgtrader.com/3d-models/animal/other/horse-pack-6-breeds) |

### 2.3 Quarter Horse и американские породы

| Модель | R/A | Формат | Цена | Лицензия | Ссылка |
|---|---|---|---|---|---|
| Horses of Different Breeds Pack (vfxcgartist, CGTrader): Bay и Dun Quarter Horse, Buckskin Morgan, Bay Tennessee Walker, Chestnut Saddlebred, Black Clydesdale, 2 Friesian, 2 Welsh Pony и др.; 14 моделей | **не ригнуты, не анимированы** (0/14) | BLEND, FBX, OBJ, GLTF и др.; high, mid и low poly | $137,50 | Royalty Free; помечен «AI GENERATED»; CGTrader с 15.05.2026 запрещает AI-обучение ⚠️AI | [cgtrader](https://www.cgtrader.com/3d-model-collections/horses-of-different-breeds-pack) |

Отдельной ригнутой Quarter Horse с открытой лицензией не нашлось. Практичнее получить этот тип пресетом в Procedural Horse Collection или в Daz (Muscular / Massive).

### 2.4 Тяжеловозы (Shire, Clydesdale, Percheron, Friesian)

| Модель | R/A | Формат | Цена | Лицензия | Ссылка |
|---|---|---|---|---|---|
| Daz: Clydesdale, Shire, Suffolk (DA Breeds), Draft и Massive (Phenotypes) | морфы на риге Horse 3 | Daz → Blender | $24,99 за пакет | Daz EULA | см. 2.1 |
| Procedural Horse Collection: Shire, Friesian (+ feathering-волосы) | R/A | Blender | $9–18 | GPL (?) | см. 2.1 |
| Rigged and Animated Horse V2 Clydesdale (TurboSquid) | R/A по названию | не проверено | не проверено | TurboSquid ⚠️AI | [turbosquid](https://www.turbosquid.com/3d-models/cavalo-montado-e-animado-v2-clydesdale-953668) |
| Black Clydesdale, Friesian ×2 из пакета CGTrader (2.3) | нет рига | BLEND | в пакете | ⚠️AI | см. 2.3 |

Percheron отдельной моделью не найден (не проверено).

### 2.5 Пони (Shetland, Welsh, Icelandic, Miniature)

| Модель | R/A | Формат | Цена | Лицензия | Ссылка |
|---|---|---|---|---|---|
| Daz: Pony, Dwarf (Phenotypes), Pony (DA Breeds) | морфы | Daz | $24,99 | Daz EULA | см. 2.1 |
| Procedural Horse Collection: Icelandic, Miniature | R/A | Blender | $9–18 | GPL (?) | см. 2.1 |
| Realistic Shetland Pony (3d_molier, TurboSquid) | риг не указан | 19,1k полигонов; Blender 2.8 EEVEE scene, FBX, glTF, USD | $99 | TurboSquid ⚠️AI | [turbosquid](https://www.turbosquid.com/3d-models/3d-realistic-shetland-pony-2239776) |
| Shetland pony (white, long mane) fur rigged (CGTrader) | R по названию | не проверено | не проверено | CGTrader ⚠️AI | [cgtrader](https://www.cgtrader.com/3d-models/animal/mammal/shetland-pony-white-fur-rigged) |
| Welsh Pony ×2 из пакета CGTrader (2.3) | нет рига | BLEND | в пакете | ⚠️AI | см. 2.3 |

### 2.6 Жеребята

| Модель | R/A | Формат | Цена | Лицензия | Ссылка |
|---|---|---|---|---|---|
| **3D Horse – Foal** (Radbill, TurboSquid) | R (48 костей) / A 65+: idle, walk, trot, run, jump, swim, **eat, sleep** | 11,1k полигонов, 4 LOD; **Blend (4.2)**, FBX, OBJ | $30 | TurboSquid ⚠️AI: нужен запрос на use@turbosquid.com | [turbosquid](https://www.turbosquid.com/3d-models/3d-horse-foal-model-2487065) |
| Daz: Foal (Phenotypes и DA Breeds, «Add Foal») | морфы | Daz | $24,99 | Daz EULA | см. 2.1 |
| Procedural Horse Collection: возрастной слайдер от жеребёнка | R/A | Blender | $9–18 | GPL (?) | см. 2.1 |

### 2.7 Осёл и мул (опционально)

Daz Phenotypes: Donkey ($24,99). Отдельные модели не искались.

### 2.8 Не проверено или не найдено

- **Reallusion** (iClone): есть «Horse & Tack» и «Medieval Horse» ([marketplace.reallusion.com](https://marketplace.reallusion.com/horse-and-tack-farm-horse), [3D Horse Animation combo](https://reallusion.com/ContentStore/iClone/pack/3D-Horse-Animation-Horse-and-Tack-Combo/default.html)). Цена, экспорт в FBX и AI-условия не проверены: страница не отдала текст.
- **Unity Asset Store:** Horse AnimSet Pro (Malbers), Realistic Horse Herd (3D Bear). Это сравнение анатомии из [блога The Mane Quest](https://themanequest.com/blog/2022/9/16/new-animated-horse-asset-does-horse-herd-by-3d-bear-beat-horse-animset-pro-in-anatomical-accuracy); лицензии не проверены.
- **«3DHorse»** как отдельная площадка не найдена.
- **Truebones:** бесплатный «Zoo» из 75+ животных в FBX и BVH ([gumroad](https://truebones.gumroad.com/p/free-truebones-zoo-over-75-animated-animals-with-textures-in-fbx-format)) и платный «Animated Animals BUNDLED 3-D Dataset Pak», $99+ ([gumroad](https://truebones.gumroad.com/l/grtfu)). Есть ли там лошадь и какая лицензия, со страниц не видно (не проверено).

---

## 3. Движения и мокап для замены ручных поз

| Источник | Что есть | Формат | Лицензия | Ссылка |
|---|---|---|---|---|
| **PFERD** (Li et al., Sci. Data 2024) | 5 лошадей: шведская теплокровная (178 см), Irish Pony (130 см), **Miniature Shetland** (76 см), Lusitano (157 см), Connemara (142 см); 46 последовательностей, около 58 мин; standing, walk, trot, canter; у двух лошадей piaffe, passage, rearing, kicking, jumping, **lying/sitting**; мокап 240 Гц, 117–132 маркера, 10 видеокамер, 2D-точки, силуэты | C3D, **FBX** на каждый trial, `*_hsmal.npz` (параметры hSMAL) | код CC BY-NC-SA 4.0; у датасета свои условия на Dataverse (**не проверено**: сайт недоступен); статья CC BY 4.0 | [статья](https://pmc.ncbi.nlm.nih.gov/articles/PMC11096353/), [GitHub](https://github.com/Celiali/PFERD), [DOI 10.7910/DVN/2EXONE](https://doi.org/10.7910/DVN/2EXONE) |
| **Vienna Horse Data Collection** | мокап четвероногих в разных классах движения | не указан | **CC BY-SA 3.0** | [horse.cs.uni-bonn.de](https://horse.cs.uni-bonn.de/vhdc-home.html) |
| **Take4D / Equine Locomotion** | мокап на тредмиле и в свободном движении, переходы между аллюрами | FBX | «non distribution, non exclusive, all rights reserved», по запросу; цена не указана | [FAQ](https://horselocomotion.c4279880.myzen.co.uk/horse_motion_capture_data_faq.html) |
| Feral Motion (Fab), см. 2.2 | 20 клипов, включая **лечь, лежать, дремать, встать, пастись** | FBX, Blender | Allows usage with AI: No ⚠️ | см. 2.2 |
| ARP Horse Animations Pack (Superhive) | 15 клипов: Idle, Walk, Trot, Canter, Gallop, GetUP, HoofScrape, Bucking и др.; нужен Auto-Rig Pro, ретаргет через dummy-риг | Blender 3.1–4.1 | **GPL**, $18 | [superhive](https://superhivemarket.com/products/arp--horse-animations-pack) |
| TurboSquid Foal (2.6) | 65+ клипов, включая eat и sleep | Blend | ⚠️AI | см. 2.6 |
| Rokoko Motion Library | лошадиных клипов не найдено (не проверено) | | | [rokoko.com/motion-library](https://rokoko.com/motion-library) |

**Чем это полезно для NOCTALO.** Поведение в деннике в основном медленное: стоит, ест с пола, отдыхает на трёх ногах, ложится и встаёт. Быстрые аллюры почти не нужны. PFERD покрывает стойку, переходы и лежание/сидение на реальной кинематике и сразу в hSMAL. Пространство поз hSMAL можно перенести на VAREN: VAREN добавляет к суставам hSMAL только 2 лопатки, но отображение суставов нужно проверить. Для лежания стоит дополнить PFERD клипами Lie Down / Get Up (Feral Motion) или Dessie-подобной выборкой поз (Dessie брал позы именно из PFERD).

---

## 4. Топ-5 рекомендаций

| # | Что | Стоимость | Почему |
|---|---|---|---|
| 1 | **VAREN** + свой импорт в Blender (shape keys и armature) + шерсть, грива и UV с текущей модели | $0, регистрация | Единственная модель формы, выученная на реальных лошадях от пони до крупных. Даёт непрерывное разнообразие сложения и согласованную анатомию; 22 точки привязываются к вершинам. Лицензия разрешает некоммерческие исследования. Перед публикацией рендеров нужно письменно подтвердить у MPI, что их можно выкладывать. |
| 2 | **PFERD** (мокап + hSMAL) для поз и переходов, включая лежание | $0 | Реальная кинематика 5 лошадей трёх размеров, включая мини-Шетланда. Можно заменить часть из 43 ручных поз и 14 клипов. Условия Dataverse и hSMAL прочитать до использования; учесть пункт hSMAL про surveillance. |
| 3 | **Procedural Horse Collection** (Superhive) | $18 (Commercial) | Нативно в Blender, 23 породы, жеребёнок и старая лошадь, strand hair, IK-риг, клип grazing. Быстрее всего даёт пони, тяжеловозов и жеребят без своего кода. Указана GPL: при подтверждении риск по датасету минимален. Модель новая, качество нужно проверить на 3–5 рендерах в своём деннике. |
| 4 | **Daz Horse 3 + Phenotypes + DA Breeds (+ DA Ultimate Morph Pack)** через Diffeomorphic | около $90 без Morph Pack (39,99 + 24,99 + 24,99) | Явные пресеты пород: Arabian, Clydesdale, Shire, Suffolk, Pony, Foal, Donkey. Подходят как ориентиры для подбора β в VAREN или как отдельная вторая модель. EULA ограничивает только генеративный ИИ, 2D-рендеры публиковать можно. Daz продаёт собственные AI-датасеты, поэтому для публичного датасета разумно получить письменное OK. |
| 5 | **ARP Horse Animations Pack** (GPL, $18) и/или **WildMesh demo** (CC BY-NC, бесплатно) как второй независимый меш | $0–18 | Юридически самые чистые готовые ассеты. Второй меш с другой топологией и текстурой полезен для проверки на чужой модели (train на модели A, test на модели B). |

Не рекомендуются для публикуемого датасета без письменного разрешения: модели с TurboSquid (включая жеребёнка за $30 и Shetland за $99), CGTrader (после 15.05.2026, особенно с пометкой «no AI»), Fab-ассеты с «Allows usage with AI: No». Если разрешение получено, жеребёнок с TurboSquid лучше всего закрывает группу жеребят (eat и sleep в Blender).

## 5. Юридические риски

1. **Генеративный ИИ против discriminative ML.** Fab, Sketchfab NoAI и Daz буквально запрещают генеративное использование. Pose/behaviour-модель генеративной не является, но формулировки толкуются по-разному, а Epic советует консультироваться с юристом. TurboSquid и CGTrader запрещают любое ML без разрешения.
2. **Публикация датасета.** Выкладывать можно только рендеры и разметку, без мешей, текстур и `.blend`. Daz прямо запрещает рендеры, из которых можно извлечь Content. Маски и depth в общем случае безопасны; облака вершин или меши в truth JSON не публиковать.
3. **Научные модели MPI** (VAREN, hSMAL, SMAL): только некоммерческое использование, без распространения модели и её модификаций. В hSMAL есть явный запрет surveillance. Если проект станет коммерческим (стартап, продукт для конюшен), нужна коммерческая лицензия (ps-license@tue.mpg.de).
4. **AI-сгенерированные ассеты** (Feral Motion: меш из Meshy; пакет пород на CGTrader с пометкой «AI GENERATED»): неясно, кому принадлежат права на меш, и анатомия может быть неточной.
5. **Условия меняются:** CGTrader в 2026, Superhive в октябре 2026 (спор об opt-out), Fab в октябре 2026. В репозитории стоит хранить PDF-снимки лицензий на дату покупки и указать их в datasheet датасета.
6. **GPL у Superhive:** GPL распространяется на код и `.blend`, но не на рендеры. При этом файл `.blend` с GPL нельзя выкладывать с несовместимой лицензией.

## 6. Что не проверено

- Число компонент формы VAREN, наличие UV у VAREN-меша, точные имена полей в `VAREN.pkl`.
- Лицензия датасета PFERD на Dataverse (сайт недоступен из этой сессии).
- Полный текст лицензии SMAL; цена DA Ultimate Morph Pack; цены на Fab (страницы их не отдали).
- Состав Truebones Zoo (есть ли лошадь); Reallusion; Unity-ассеты; Percheron.
- Качество переноса волос Procedural Horse Collection и Daz → Blender на Metal (M4 16 GB) и время рендера с strand hair.
