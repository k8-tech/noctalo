# 03. Открытые датасеты для NOCTALO-22 (лошадь в деннике, CCTV)

Дата проверки: 2026-12-10. Все ссылки ниже открыты через WebFetch/WebSearch в этой сессии, если не написано иное. Ограничения проверки:
- из shell-контейнера закрыты zenodo.org, huggingface.co, github.com (API), mousemotorlab.org, polyhaven/ambientcg, images.cocodataset.org; открыты `raw.githubusercontent.com` и `pypi.org`. Поэтому «жива ли ссылка» = страница прочитана через WebFetch (иногда это кэш-копия, дата кэша указана) или README прочитан через raw.githubusercontent.
- Прямые ссылки Google Drive / OneDrive / Baidu взяты из официальных README, но **сами не открывались** (помечены «из README»).
- Лимит WebFetch в сессии был исчерпан к концу работы, поэтому несколько пунктов помечены «не проверено».

Схема NOCTALO-22 (из `noctalo-22-labelling-spec.md`): 0 l_eye, 1 r_eye, 2 nose, 3 neck (затылок), 4 tail_base, 5 l_shoulder, 6 l_carpus, 7 l_front_hoof, 8 r_shoulder, 9 r_carpus, 10 r_front_hoof, 11 l_stifle, 12 l_hock, 13 l_hind_hoof, 14 r_stifle, 15 r_hock, 16 r_hind_hoof, 17 l_ear (кончик), 18 r_ear (кончик), 19 withers, 20 croup, 21 tail_tip. Индексы 0–16 = порядок AP-10K.

---

## 0. Сводная таблица

| # | Датасет | Что внутри | Лошади | Лицензия | Доступ | Покрытие 22 точек | Использование |
|---|---|---|---|---|---|---|---|
| A1 | **AP-10K** | 10 015 изобр., 54 вида / 23 семейства, 17 kp; +~50k без kp | есть (доля не проверена) | CC-BY-4.0 по README (MMPose пишет «non-commercial only» — расхождение) | Google Drive / Baidu (из README) | 17/22, прямое совпадение порядка | предобучение 17 kp, ab-initio фильтр по лошадям |
| A2 | **APT-36K** | 2 400 клипов × 15 кадров = 36 000 кадров, 53 006 инстансов, 30 видов, 17 kp | не указано на странице | MIT (README) | OneDrive (из README) | 17/22 (та же схема) | предобучение, видео/трекинг |
| A3 | **APTv2** | 2 749 клипов, 41 235 кадров, 84 611 инстансов, 30 видов | не указано | Apache-2.0 | OneDrive (из README) | 17/22 (вероятно, та же схема — не проверено) | то же, что APT-36K |
| A4 | **Animal-Pose** (Cao 2019) | 5 классов (dog, cat, sheep, cow, horse), 3 608 train+val изобр. / 5 117 аннот. + 1 000 test, 20 kp | класс horse (кол-во не проверено) | не проверено (VOC-изображения — условия Flickr/VOC) | VOC2012 + аннотации MMPose | ~15/22 (есть Withers, EarBase ≠ кончик уха) | дообучение, eval |
| A5 | **Horse-10 / Horse-30** (Mathis, WACV 2021) | 30 чистокровных, 8 114 кадров, 22 kp (свои), вид сбоку | 100 % | CC BY-NC 4.0 (mousemotorlab) / CC BY-NC-SA 4.0 (HF-карточка) — расхождение | HF `mwmathis/Horse-30` (~850 MB), аннот. MMPose | ~12/22 (одна сторона тела) | OOD-оценка по мастям, дообучение |
| A6 | **SuperAnimal-Quadruped-80K** + модель SuperAnimal-Quadruped | ~80K изобр. (AwA-Pose, AnimalPose, AcinoSet, Horse-30, StanfordDogs, AP-10K, iRodent, APT-36K), 39 kp | включает Horse-30 | Modified MIT: academic, non-commercial only | Zenodo, 45.9 GB; модель на HF | до 22/22 (есть earend, tail_end, back_*) | **учитель для псевдо-разметки** реальных видео (уши, хвост) |
| A7 | **Animal3D** (ICCV 2023) | 3 379 изобр., 40 видов млекопитающих, 26 kp + SMAL + маски | семейство «horse» есть | не указана | Google Drive (страница проекта) | частично (не проверено) | 3D-приор позы, проверка поз генератора |
| A8 | **TigDog** (Del Pero et al.) | лошади: 100 шотов YouTube, 16 000 кадров с 19 landmarks | 100 % в horse-части | не проверено | страница проекта не открылась | ~12/22 | доп. eval/видео |
| A9 | **StanfordExtra / Ultralytics dog-pose** | ~12k собак, 24 kp; dog-pose: 6 773 train / 1 703 val | 0 | StanfordExtra: MIT (с 02-NOV-2024); dog-pose.yaml: AGPL-3.0 | Google-форма; dog-pose.zip | — | только как образец методики (YOLO-pose на животном) |
| A10 | **MBW-Data** (NeurIPS 2022) | 16 154 инстансов, 7 категорий, 2 вида камер | нет (обезьяны, тигр, рыба и др.) | не указана | GitHub + zip | — | методика multi-view bootstrapping |
| A11 | **PFERD** (Sci Data 2024) | 5 лошадей, 10 синхр. камер + 56 mocap, >100 маркеров, hSMAL | 100 % | не проверено (на Dataverse) | Harvard Dataverse doi:10.7910/DVN/2EXONE | 3D-маркеры → любые точки | эталон анатомии/поз для риг-а, 3D-eval |
| A12 | Roboflow Universe horse-pose | 267 изобр. (test-akqok), 521 изобр. (horses-emeth, конкур) | 100 % | CC BY 4.0 | Roboflow API | схема kp не указана | мелкий доп. реал, проверить схему |
| B1 | **COCO 2017** (horse) | класс horse: боксы + маски | — | аннот. CC BY 4.0 / изображения Flickr — не проверено (страница TOU не прочиталась) | cocodataset.org | — | детектор, маски для copy-paste |
| B2 | **Open Images V7** (Horse) | ~9 млн изобр., 1.74 млн train; есть detections/segmentations | класс Horse | CC-BY-2.0 (по FiftyOne docs) | FiftyOne zoo | — | детектор, маски |
| B3 | **Objects365** | 1 742 289 train + 80 000 val, 365 классов, ~30 млн боксов; класс 78 = Horse | — | CC BY 4.0 (по Ultralytics docs) | Ultralytics yaml (~712 GB) | — | детектор (выборочно) |
| B4 | LVIS | маски, длинный хвост классов | — | не проверено | lvisdataset / Ultralytics | — | маски (опционально) |
| B5 | ADE20K | сцены с сегментацией | — | не проверено (страница terms не прочиталась) | регистрация | — | фоны (опционально) |
| B6 | Roboflow **watchorse_2** (dlabequicare) | классы horse, feeder, horse face, person | 100 % | CC BY 4.0 | Roboflow API | — | вероятно денниковые кадры (не проверено) — детектор/eval |
| C1 | **Animal Kingdom** (CVPR 2022) | pose 33 099 кадров, 23 kp; 50 ч видео; 140 действий; >850 видов | доля не проверена | не указана | Google-форма | ~13/22 | поведение, eval |
| C2 | **MammalNet** (CVPR 2023) | >18 000 видео, 539 ч, 173 категории, 12 поведений | не проверено | аннотации CC BY; видео — YouTube | mammal-net.github.io | — | предобучение action-модели |
| C3 | Стойловое видео (Martin-Cirera 2024; Giannone 2026; SlowFast 2024; Pokropek; Ask 2024; Broomé PF/EOP(j)) | см. §3 | 100 % | **не опубликовано / по запросу** | email авторам | — | **главная цель для запросов** |
| D1 | **Places365** | категории `/s/stable`, `/b/barn`, `/b/barndoor`, `/c/corral`, `/f/farm` | — | изображения — права у владельцев; модели CC BY | data.csail.mit.edu | — | реальные фоны конюшен |
| D2 | **Poly Haven** | HDRI, текстуры, модели | — | CC0 | polyhaven.com / API | — | освещение, рандомизация |
| D3 | **ambientCG** | PBR-материалы | — | CC0 | ambientcg.com | — | текстуры стен/пола/подстилки |
| D4 | **LILA camera traps** (source.coop) | десятки фотоловушечных наборов, есть ночной IR (Lindenthal) и тепловизор (NZ Thermal) | ослы в Lindenthal; лошадей не указано | в основном CDLA-permissive | S3 / HTTP | — | эталон ночного IR-шума/контраста |

---

## 1. Категория A — ключевые точки животных/лошадей

### A1. AP-10K
- Репозиторий: https://github.com/AlexTheBad/AP-10K (README прочитан через raw) и зеркало https://github.com/superz678/ap-10k (WebFetch). 10 015 изображений, 23 семейства, 54 вида, ещё ~50k изображений только с метками вида. 17 kp: L/R Eye, Nose, Neck, Root of Tail, L Shoulder, L Elbow, L Front Paw, R Shoulder, R Elbow, R Front Paw, L Hip, L Knee, L Back Paw, R Hip, R Knee, R Back Paw.
- Лицензия: README — «The dataset follows CC-BY-4.0 license». Документация MMPose (https://mmpose.readthedocs.io/en/0.x/tasks/2d_animal_keypoint.html) пишет «for non-commercial use only». Для учебного проекта не проблема, для коммерции — уточнять.
- Скачивание (из README, не открывалось): Google Drive `1-FNNGcdtAQRehYYkGY1y4wzFNg4iWNad`; полная версия с неразмеченными `1HNBy7fzF7EgIzM1JTJFYwpQFaWjwDeXD`; Baidu `https://pan.baidu.com/s/1tBGHjHIjDBV9Wcwy_Y2pkw` (код 6uz6).
- Доля лошадей: в README не указана — посчитать по `categories` в json после скачивания (в README упомянуто, что есть семейства и виды; точное имя категории не проверено).
- Маппинг: индексы 0–16 совпадают 1:1. По нашей спецификации: AP-10K «hip» у копытных = stifle, «knee» = hock, «elbow» (передняя нога) ≈ carpus — приблизительно, проверить визуально. Точки 17–21 отсутствуют → visibility=0 / маска в loss.
- Использование: предобучение 17 kp (все виды) → дообучение на лошадях/копытных AP-10K → затем синтетика NOCTALO-22.

### A2–A3. APT-36K и APTv2
- APT-36K: https://github.com/pandorgan/APT (README через raw): 2 400 клипов × 15 кадров = 36 000 кадров, 30 видов, 17 kp (два глаза, нос, шея, хвост, 2 плеча, 2 локтя, 2 колена, 2 бедра, 4 лапы), COCO-формат, «This project is under MIT licence». Ссылки OneDrive (из README): `https://1drv.ms/u/s!AimBgYV7JjTlgcZ9zLyl5KnM3dKMgg?e=uaaLz5` (изображения+аннотации), `https://1drv.ms/u/s!AimBgYV7JjTlgTuYdjjtYON3sxEZ?e=5deTDn` (аннотации). 53 006 инстансов (по WebFetch страницы).
- APTv2: https://github.com/ViTAE-Transformer/APTv2 — 2 749 клипов, 41 235 кадров, 84 611 инстансов, 30 видов, Apache-2.0, OneDrive `https://1drv.ms/f/s!AimBgYV7JjTlgckmLjVg2Z7B3DZXeQ?e=cHUoj9`. Список видов на странице не приведён → наличие лошадей не проверено.
- Маппинг: та же 17-точечная схема (для APTv2 — не проверено). Плюс: это кадры из видео (YouTube) — ближе к видео-домену, есть трек-ID → можно учить временную согласованность.

### A4. Animal-Pose (Cao et al., ICCV 2019)
- Статья: https://openaccess.thecvf.com/content_ICCV_2019/papers/Cao_Cross-Domain_Adaptation_for_Animal_Pose_Estimation_ICCV_2019_paper.pdf. Домашняя страница https://sites.google.com/view/animal-pose/ (не открывалась).
- По MMPose: train+val 3 608 изобр. / 5 117 аннот. (изображения из PASCAL VOC2012 для 5 классов, включая horse), test 1 000 изобр.; готовые аннотации: https://download.openmmlab.com/mmpose/datasets/animalpose_annotations.tar.
- 20 kp (MMPose config `configs/_base_/datasets/animalpose.py`, прочитан через raw): L_Eye, R_Eye, L_EarBase, R_EarBase, Nose, Throat, TailBase, Withers, L/R_F_Elbow, L/R_B_Elbow, L/R_F_Knee, L/R_B_Knee, L/R_F_Paw, L/R_B_Paw.
- Маппинг (предварительно): Eye→0/1, Nose→2, TailBase→4, Withers→19, F_Knee→carpus (6/9), F_Paw→front_hoof (7/10), B_Knee→hock (12/15), B_Paw→hind_hoof (13/16), B_Elbow→stifle (11/14)? — требует визуальной проверки. EarBase ≠ кончик уха (17/18), Throat ≠ neck (затылок). Нет shoulder, croup, tail_tip.
- Лицензия: не проверено.

### A5. Horse-10 / Horse-30
- https://mousemotorlab.org/horse10 (кэш WebFetch) и HF-карточка https://huggingface.co/datasets/mwmathis/Horse-30. 30 чистокровных лошадей (аукционы, фермы), 8 114 кадров, 22 точки, 3 сплита по 10 лошадей; ~850 MB (DLC-проект). Аннотации COCO-стиля от MMPose: https://download.openmmlab.com/mmpose/datasets/horse10_annotations.tar.
- Лицензия: mousemotorlab — CC BY-NC 4.0; HF-карточка — CC BY-NC-SA 4.0. Некоммерческая в любом случае.
- 22 kp (MMPose docstring): Nose, Eye, Nearknee, Nearfrontfetlock, Nearfrontfoot, Offknee, Offfrontfetlock, Offfrontfoot, Shoulder, Midshoulder, Elbow, Girth, Wither, Nearhindhock, Nearhindfetlock, Nearhindfoot, Hip, Stifle, Offhindhock, Offhindfetlock, Offhindfoot, Ischium.
- Маппинг: Nose→2; Eye→0 или 1 (одна сторона, зависит от ракурса); Near*/Off* — по конной терминологии near = левая сторона лошади (проверить на визуализации): Nearknee→6, Nearfrontfoot→7, Offknee→9, Offfrontfoot→10, Nearhindhock→12, Nearhindfoot→13, Offhindhock→15, Offhindfoot→16; Wither→19; Shoulder/Stifle — одна точка на видимой стороне (→5/8, 11/14). Hip (маклок) и Ischium ≈ около croup/tail_base, но не совпадают. Нет ушей, хвоста, neck.
- Использование: **лучший горизонтальный тест на обобщение по мастям** (train на 10 лошадях, test на 20 других) — именно то, что нужно для проверки 21 масти генератора. Ракурс (сбоку, на улице) далёк от CCTV сверху.

### A6. SuperAnimal-Quadruped (DeepLabCut)
- Датасет: Zenodo https://zenodo.org/records/10619173 — v1 файл `Quadruped80K.tar.gz` 45.9 GB (MD5 3000a2cbd1db694f7ce075b5c15e19b8, прямой URL `https://zenodo.org/records/10619173/files/Quadruped80K.tar.gz?download=1`); актуальная **v2 (опубл. 21.06.2024)** — `Quadruped80K_20240925.tar.gz`, 45.9 GB, MD5 6df48c093d118afc430902f4fe69358b, через https://zenodo.org/records/10619173/latest. Состав: AwA-Pose, AnimalPose, AcinoSet, Horse-30, StanfordDogs, AP-10K, iRodent, APT-36K.
- Лицензия (Zenodo и HF model card): Modified MIT, «for academic, non-commercial purposes only», запрет на использование во вред животным; коммерция — по договорённости с M. Mathis.
- Статья (Nat. Commun. 2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880. 39 kp: nose, upper_jaw, lower_jaw, mouth_end_right/left, right/left_eye, right/left_earbase, right/left_earend, right/left_antler_base/end, neck_base, neck_end, throat_base, throat_end, back_base, back_end, back_middle, tail_base, tail_end, front_left/right_thai(thigh), front_left/right_knee, front_left/right_paw, back_left/right_paw, back_left/right_thai, back_left/right_knee, belly_bottom, body_middle_right/left.
- Модель: https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped; документация https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html — `superanimal_quadruped` + `hrnet_w32` + детектор `fasterrcnn_resnet50_fpn_v2`, опция `video_adapt`. PyPI: `deeplabcut` 3.0.3 (LGPL-3.0).
- Маппинг: eye→0/1, nose→2, tail_base→4, front_*_knee→carpus, front_*_paw→front_hoof, back_*_knee→hock, back_*_paw→hind_hoof, **earend→17/18 (кончик уха — как у нас)**, **tail_end→21**. Неоднозначно (проверить по keypoint guide): thai→shoulder/stifle, neck_end/neck_base→neck/withers, back_base/back_end→withers/croup.
- Использование: **единственный открытый источник, покрывающий все 22 точки** → учитель для псевдо-разметки реальных CCTV-видео (особенно уши, хвост, холка, круп), затем фильтрация по уверенности + ручная правка. Сам 46 GB архив нужен только если хотите переобучать.

### A7. Animal3D
- https://xujiacong.github.io/Animal3D , статья https://arxiv.org/abs/2308.11737v2. 3 379 изобр., 40 видов млекопитающих, 26 kp, SMAL-параметры, маски; Google Drive `https://drive.google.com/drive/folders/17KRe8Z7jCZNDeBu45Wx2zS8Yh2tV_t2v` (со страницы). Лицензия не указана. Есть «horse family» (5 семейств: dog, tiger, cow, horse, hippo); есть ли вид «лошадь» — не проверено.
- Использование: SMAL-позы лошадиного семейства как приор/проверка правдоподобия поз 43+14 клипов генератора; 2D-kp — для eval (маппинг не проверен).

### A8. TigDog
- Статья Del Pero et al.: https://arxiv.org/pdf/1511.09319 — 100 шотов с лошадьми (YouTube-Objects, низкое разрешение), 16 000 кадров с 19 landmarks (глаза, шея, подбородок, копыта, «hips», колени). Страница проекта http://groups.inf.ed.ac.uk/calvin/proj-pots/page/ **не открылась** (client_error) → доступ не проверен. Лицензия не проверена.
- Использование: видео-лошади, полезно для проверки временной стабильности; приоритет низкий.

### A9. StanfordExtra / dog-pose (только методика)
- https://github.com/benjiebob/StanfordExtra: ~12k собак, 2D kp + маски; аннотации через Google-форму `https://forms.gle/sRtbicgxsWvRtRmUA`; «As of 02-NOV-2024, this dataset is now MIT licensed».
- Ultralytics dog-pose (https://docs.ultralytics.com/datasets/pose/dog-pose): 6 773 train / 1 703 val, 24 kp, `https://github.com/ultralytics/assets/releases/download/v0.0.0/dog-pose.zip`; yaml под AGPL-3.0. Полезно как готовый пример `kpt_shape`, `flip_idx` для четвероногого в Ultralytics.

### A10. MBW (Multi-view Bootstrapping in the Wild)
- https://github.com/mosamdabhi/MBW-Data — 16 154 инстансов, 7 категорий (рыбы, шимпанзе, колобус, тигр и др.), 2 вида камер, ручная разметка 1–2 % кадров. Лошадей нет. Лицензия не указана. Ценность — методика: 2 камеры в деннике + NRSfM-бутстрап может дать 3D-разметку почти без ручного труда.

### A11. PFERD — Poses for Equine Research Dataset
- https://celiali.github.io/PFERD/ ; статья https://www.nature.com/articles/s41597-024-03312-1 (через fetch не открылась); данные: Harvard Dataverse https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/2EXONE. 5 лошадей, 10 синхронных RGB-камер, Qualisys 56 камер, >100 маркеров, hSMAL; движения шаг/рысь, свечка, удары и т. п. Лицензия датасета не проверена (на странице CC BY-SA относится к шаблону сайта).
- Использование: реальные 3D-траектории лошади → проверка/донастройка рига и поз Blender; 3D-eval. Не CCTV-домен.

### A12. Roboflow Universe (лошади, keypoints)
- https://universe.roboflow.com/test-akqok/horse-pose-estimation-8egum — 267 изобр., 1 класс horse, CC BY 4.0, схема kp не указана.
- https://universe.roboflow.com/horses-emeth/horse-pose-estimation-rxehu — 521 изобр., классы People/Horse/HorseRider/JumpingDefense (конкур), CC BY 4.0.
- Найдены, но не открыты (лимит): https://universe.roboflow.com/bataai/horse-pose-gudtd , https://universe.roboflow.com/equiai/horse-pose-estimation/dataset/3 , https://universe.roboflow.com/tods-projects/horse-pose-t2ekr — не проверено.
- Специальных «стойловых» keypoint-наборов на Roboflow не найдено.

---

## 2. Категория B — детекция/сегментация лошадей

- **COCO 2017**: класс horse (боксы+маски). Число horse-изображений и лицензия в этой сессии не проверены (скачивание аннотаций из контейнера заблокировано, страница Terms of Use рендерится JS). Использование: детектор, маски для copy-paste лошадей на фоны денников.
- **Open Images V7**: FiftyOne docs https://docs.voxel51.com/dataset_zoo/datasets/open_images_v7.html — лицензия CC-BY-2.0, train 1 743 042 / test 125 436 / val 41 620 изображений, label types включают `detections` и `segmentations`; загрузка по классу через `classes=[...]`. Наличие класса "Horse" в сегментации — проверить `get_segmentation_classes()`.
- **Objects365**: https://docs.ultralytics.com/datasets/detect/objects365 — 1 742 289 train + 80 000 val, 365 классов, ~30 млн боксов, CC BY 4.0 (по Ultralytics), класс 78 «Horse», полный объём ~712 GB → брать только выборку по классу Horse.
- **LVIS**: https://docs.ultralytics.com/datasets/detect/lvis — лицензия не проверена. Опционально.
- **ADE20K**: https://ade20k.csail.mit.edu/ , условия https://ade20k.csail.mit.edu/terms (не прочитаны — лимит), доступ через https://ade20k.csail.mit.edu/request_data/index.php. Наличие сцены «stable» не проверено. Для фонов лучше Places365 (D1).
- **Roboflow watchorse_2**: https://universe.roboflow.com/dlabequicare/watchorse_2 — классы horse, feeder, horse face, person; CC BY 4.0; количество изображений и тип камеры не указаны. По классам (кормушка) похоже на денник — **посмотреть вручную в первую очередь**, может быть реальным CCTV-доменом.
- Прочие Roboflow «horse detection» (много мелких проектов, напр. https://universe.roboflow.com/emmanuel-odigie-emmanuel/horse-detection-v5fur , https://universe.roboflow.com/hselaba15/horse-detection-te2or) — не проверялись, качество неизвестно.

---

## 3. Категория C — поведение лошадей / видео

### Стойловое (box) видео — публично НЕТ, только по запросу
| Работа | Сетап | Данные |
|---|---|---|
| **Martin-Cirera et al. 2024**, Biosystems Eng. 242 (open access CC BY 4.0: https://phaidra.vetmeduni.ac.at/o:3548) | GoPro Hero 4, time-lapse 2 fps, ветклиника; для kp: 36 видео, 27 лошадей, по 3–4 ч, ~780 000 кадров → 6 000 кадров k-means (5 899 с лошадью, 101 пустых) | В PDF (`BE_106082.pdf`) **нет раздела Data availability** и ссылок на данные → не опубликовано; запрос авторам (Vetmeduni Vienna) |
| **Giannone et al. 2026**, Veterinary Quarterly 46(1) 2665442 (PDF: https://cris.unibo.it/retrieve/707de8bd-be2a-4637-afc2-f50fdac94565/Monitoring%20horse%20behaviour%20with%20deep%20learning%20models.pdf) | 1 лошадь, бокс 3×3 м, HIKVISION DS-2CD2T87G2H-LI4 (8 MP) над дверью, сверху; 29 суток; 6 186 кадров для обучения, YOLOv8 det + YOLOv8-pose 8 kp | Нет data availability; «The dataset will be progressively expanded and made publicly available» → **следить / написать** — это ровно ваш CCTV-домен |
| **Sleeping and Eating… Improved SlowFast** (Sensors 2024, https://pmc.ncbi.nlm.nih.gov/articles/PMC11645009/) | 12 лошадей в индивидуальных денниках, камера на балке, 1920×1080, 30 fps; стоя / sternal / lateral recumbency, сон, еда | «Data are available on request from the authors» |
| **Pokropek, Broomé, Andersen, Kjellström** (https://arxiv.org/pdf/2306.05311) | 4 камеры в углах над лошадью, 13 лошадей (9 с болью), ~45 мин записи, ~20 fps, 28 kp, 3D-скелет; поведение: движение, еда, стояние | Публичность не указана |
| **Ask et al. 2024**, Sci Rep 14:129 (https://pmc.ncbi.nlm.nih.gov/articles/PMC10762010) | 8 лошадей, ортопедическая боль (LPS), 4 **ИК-камеры на денник**, 348 последовательностей, 892.5 мин, 37 072 EquiFACS-аннотаций | Сводные данные в supplementary; «raw annotation dataset is available from the corresponding author (KA) on reasonable request» |
| **Broomé et al. PF / EOP(j)** (https://arxiv.org/pdf/2105.10313v3; код https://github.com/sofiabroome/painface-recognition) | PF: 6 лошадей, ~9.75 ч; EOP(j): 7 лошадей, ~8.7 ч | README кода: «The equine datasets have unfortunately as of yet not been possible to make public» |
| Arora et al., Sensors 2026 (https://pmc.ncbi.nlm.nih.gov/articles/PMC13075335/, код https://github.com/Samierra1410/Equine-Behaviour-Recognition-) | взаимодействие человек–лошадь, пастбища/манежи, 28 видео ~85 мин, использует AP-10K | Не стойло; данные не найдены |

Вывод: открытого стойлового CCTV-видео лошадей с разметкой **не найдено** (Zenodo/Figshare/Mendeley/Kaggle — поиск ничего релевантного не дал). Наиболее перспективные запросы: Giannone (обещают выложить), Ask/SLU (ИК-камеры в денниках), Martin-Cirera.

### Общие видео-датасеты поведения
- **Animal Kingdom** (CVPR 2022): https://sutdcv.github.io/Animal-Kingdom , статья https://arxiv.org/pdf/2204.08129 — pose 33 099 кадров с 23 kp (голова, 2 глаза, 4 точки рта, плечи, локти, запястья, середина торса, бёдра, колени, лодыжки, 3 точки хвоста), 50 ч видео для grounding, 50 ч клипов, 140 действий, >850 видов. Доступ — Google-форма; лицензия не указана. Доля лошадей не проверена. Маппинг ~13/22 (+ хвост: можно взять кончик хвоста как tail_tip — не проверено).
- **MammalNet** (CVPR 2023): https://mammal-net.github.io , https://arxiv.org/abs/2306.00576v1 — >18 000 видео, 539 ч, 173 категории, 12 поведений; распространяются аннотации (CC BY), видео — ссылки YouTube; на сайте «will be made available soon» на момент кэша. Наличие лошадей не проверено.
- Horse pain датасеты публично недоступны (см. выше).

---

## 4. Категория D — фоны и текстуры для рандомизации

- **Places365**: https://github.com/CSAILVision/places365 — список категорий прочитан: `/b/barn` (40), `/b/barndoor` (41), `/c/corral` (105), `/f/farm` (138), `/s/stable` (311). Скачивание (из README): `http://data.csail.mit.edu/places/places365/places365standard_easyformat.tar` (вся база, большой архив). Права: «The copyright of all the images belongs to the image owners»; модели — CC BY. Использование: реальные фоны денников для copy-paste и для обучения дискриминатора/стиля; для публикации датасета — нельзя распространять сами изображения.
- **Poly Haven**: https://polyhaven.com/license — все ассеты CC0, коммерция разрешена, атрибуция не нужна; ToS запрещает веб-скрейпинг без разрешения → качать через официальный API/вручную, не краулером. Есть ли HDRI именно конюшни — не проверено (смотреть категории indoor/rural).
- **ambientCG**: https://ambientcg.com — «All assets are released under the Creative Commons CC0 license». Дерево, бетон, кирпич, металл решёток, солома/подстилка — для 25 шаблонов денников.
- **LILA camera traps** (https://source.coop/agentmorris/lila-wildlife): в основном лицензия CDLA-permissive; S3 `s3://us-west-2.opendata.source.coop/agentmorris/lila-wildlife/...`. Lindenthal — RGB днём и **IR ночью** (есть ослы); NZ Wildlife Thermal Imaging — тепловизор (LWIR). Использование: эталон шумов/контраста ночного активного IR для калибровки модели деградации. Тепловизионные данные (LWIR) для CCTV с ИК-подсветкой (NIR) **не подходят напрямую**.
- Отдельного открытого набора «CCTV конюшен» не найдено.

---

## 5. Что брать в первую очередь

Порядок по пользе для разрыва sim→real (PCK@0.1 0.263 на реальных кадрах):

1. **AP-10K (+ APT-36K)** — предобучение 17 точек на реальных животных, затем дообучение на синтетике с маской для 17–21.
   ```bash
   pip install gdown
   mkdir -p data/ap10k && cd data/ap10k
   gdown 1-FNNGcdtAQRehYYkGY1y4wzFNg4iWNad          # AP-10K (из README, ссылка не открывалась)
   # затем: посмотреть categories в annotations/*.json и выделить Equidae/лошадей
   # APT-36K / APTv2: OneDrive-ссылки из README, скачать вручную в браузере
   ```
2. **SuperAnimal-Quadruped как учитель псевдо-меток** на ваших реальных CCTV-видео (все 22 точки, включая уши/хвост). Запускать на Mac/GPU-машине (huggingface заблокирован в этом контейнере, на вашей машине — нет). Лицензия — только академическое использование.
   ```bash
   pip install "deeplabcut==3.0.3"   # проверить extras под вашу платформу в docs
   python - <<'EOF'
   import deeplabcut
   deeplabcut.video_inference_superanimal(
       ["stall_cam01.mp4"],
       superanimal_name="superanimal_quadruped",
       model_name="hrnet_w32",
       detector_name="fasterrcnn_resnet50_fpn_v2",
       video_adapt=True,
   )
   EOF
   ```
   Затем: маппинг 39→22, фильтр по likelihood, ручная правка в CVAT → реальный train-сет на 200–500 кадров.
3. **Horse-10** — тест обобщения по мастям (некоммерческая лицензия).
   ```bash
   wget https://download.openmmlab.com/mmpose/datasets/horse10_annotations.tar
   # изображения: HF datasets/mwmathis/Horse-30 (~850 MB) или mackenziemathislab.org/horse10
   ```
4. **Детекция**: лошади из Open Images V7 (+ COCO) — для детектора/top-down-кроппера и масок для copy-paste на фоны Places365 `stable/barn`.
   ```python
   import fiftyone as fo, fiftyone.zoo as foz   # fiftyone 1.22.1 на PyPI
   ds = foz.load_zoo_dataset("open-images-v7", split="train",
         label_types=["detections", "segmentations"], classes=["Horse"], max_samples=3000)
   # имя поля меток проверить через print(ds) перед экспортом
   ds.export(export_dir="oi_horse_yolo", dataset_type=fo.types.YOLOv5Dataset, label_field="ground_truth")
   ```
5. **Roboflow watchorse_2** — открыть вручную; если это реальные денники, использовать как eval детекции.
   ```python
   from roboflow import Roboflow   # roboflow 1.7.5
   rf = Roboflow(api_key="YOUR_KEY")
   rf.workspace("dlabequicare").project("watchorse_2").version(N).download("yolov8")  # N — номер версии со страницы
   ```
6. **Фоны/текстуры**: Places365 (`stable`, `barn`, `barndoor`, `corral`), Poly Haven HDRI и ambientCG (CC0) — в рандомизацию генератора.
7. **Письма авторам** (самый ценный реальный домен): Giannone et al. 2026 (обещают выложить, overhead Hikvision 8 MP), Ask et al. 2024 / SLU (ИК-камеры в денниках), Martin-Cirera et al. 2024, авторы SlowFast-2024 (12 лошадей в денниках).

## 6. Открытые вопросы / не проверено
- Количество лошадиных изображений в AP-10K, APT-36K, Animal-Pose, Animal Kingdom, COCO — посчитать после скачивания.
- Лицензии: Animal-Pose, Animal3D, TigDog, PFERD, LVIS, ADE20K, COCO — не подтверждены в этой сессии.
- Точная геометрия SuperAnimal `neck_base/neck_end/back_base/back_end/thai` относительно withers/croup/shoulder/stifle — сверить по keypoint guide в https://github.com/AdaptiveMotorControlLab/modelzoo-figures.
- Страница TigDog недоступна.
