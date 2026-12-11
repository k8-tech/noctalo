# 05. Предобученные модели и стратегия обучения (real:synthetic) для NOCTALO-22

Дата проверки: 2026-12-10. Все ссылки и лицензии ниже проверены в этот день (LICENSE-файлы на GitHub через raw.githubusercontent.com, версии через PyPI JSON API, статьи через arXiv/CVF). Что не удалось проверить, помечено **«не проверено»**. Помечено **[ДОКАЗАНО]**: есть опубликованный эксперимент с цифрами. **[ИНЖЕНЕРНАЯ ОЦЕНКА]**: моя рекомендация без прямого эксперимента в литературе.

Ограничение этой сессии: квота WebFetch закончилась к концу работы, а arxiv.org из shell недоступен. Поэтому часть статей (Bonetto 2023 ECMR, AP-CAP 2025, Straka WACVW 2024, «Promptable Animal Pose Tracking Across Species» 2026) указана только по названию и ссылке, их цифры **не проверены**.

---

## Часть 1. Предобученные модели

### 1.1 Детекция и сегментация

| Модель | Актуальная версия (12.2026) | Лицензия (проверена) | Ссылка | Комментарий для проекта |
|---|---|---|---|---|
| **Ultralytics YOLO26** (det/seg/pose/obb, есть YOLOE-26 open-vocab) | `ultralytics` 8.4.233 на PyPI; YOLO26 — текущее поколение; YOLO27 только «unreleased preview» в документации | **AGPL-3.0** (код и веса) + платная Enterprise License | [repo](https://github.com/ultralytics/ultralytics), [docs YOLO26](https://docs.ultralytics.com/models/yolo26), [paper arXiv 2606.03748](https://arxiv.org/abs/2606.03748), [pose docs](https://docs.ultralytics.com/tasks/pose) | YOLO26 pose использует RLE (Residual Log-Likelihood Estimation), есть опциональный NMS-free режим. Pose-веса предобучены **только на COCO-person (17 человеческих точек)**, лошадиного pose-чекпойнта нет. Детектор COCO содержит класс `horse`. |
| **RT-DETR** (v1/v2) | репозиторий lyuwenyu | Apache-2.0 | [repo](https://github.com/lyuwenyu/RT-DETR) | Классический real-time DETR, хорошая база для детектора. |
| **D-FINE** | — | Apache-2.0 | [repo](https://github.com/Peterande/D-FINE) | Сильный real-time детектор, Apache. |
| **DEIMv2** | — | **Собственная лицензия, только Non-Commercial** («No rights are granted for Commercial Use») | [repo](https://github.com/Intellindust-AI-Lab/DEIMv2) | Для студенческого исследования можно, для продукта нельзя. |
| **RF-DETR** (Roboflow) | `rfdetr` 1.13.1 (PyPI, 2026-12-08) | **Apache-2.0** для N/S/M/L detection, всех Seg (N…2XL) и **RF-DETR Keypoint (preview)**. Модели Atto/Femto/Pico/XL/2XL detection идут в `rfdetr[plus]` под PML 1.0 (не Apache) | [repo](https://github.com/roboflow/rf-detr), [README](https://cdn.jsdelivr.net/gh/roboflow/rf-detr@develop/README.md) | Бэкбон DINOv2, это даёт хорошую переносимость на новый домен. По README RF-DETR Keypoint (preview) предобучен на COCO-person: 71.8 AP50:95, 576×576. **Главная Apache-альтернатива YOLO26 для det/seg/pose.** |
| **Grounding DINO** (1.0, open) | — | Apache-2.0 | [repo](https://github.com/IDEA-Research/GroundingDINO) | Zero-shot детекция по тексту «horse». |
| **Grounding DINO 1.5 / 1.6, DINO-X** | — | **Только API**, открытых весов нет | [1.5 API](https://github.com/idea-research/grounding-dino-1.5-api), [DINO-X API](https://github.com/idea-research/dino-x-api), [paper 2405.10300](https://www.arxiv.org/abs/2405.10300), [DINO-X 2411.14347](https://arxiv.org/html/2411.14347v1) | Подходит только для разовой авторазметки через облако. Отправлять кадры с конюшен третьей стороне — вопрос приватности. |
| **OWLv2** | — | Apache-2.0 (код scenic). Лицензию весов на HF не перепроверял (**не проверено**) | [paper 2306.09683](https://arxiv.org/abs/2306.09683v3), [HF docs](https://huggingface.co/docs/transformers/en/model_doc/owlv2) | Open-vocab детектор, полезен для авторазметки. |
| **YOLO-World** | — | **GPL-3.0** (оригинальный repo). В Ultralytics — AGPL | [repo](https://github.com/AILab-CVC/YOLO-World) | Быстрый open-vocab. Для лошади вместо него проще взять COCO-детектор. |
| **YOLOE** | — | AGPL-3.0 | [repo](https://github.com/THU-MIG/yoloe) | Как YOLO-World, тоже AGPL. |
| **Florence-2** | — | MIT (заявлено на HF и в обзорах; файл LICENSE на HF сам не открывал — **частично проверено**) | [HF LICENSE](https://huggingface.co/microsoft/Florence-2-large/commits/main/LICENSE), [обзор Roboflow](https://blog.roboflow.com/florence-2/) | VLM: OD, caption, grounding. Годится как ещё один «учитель» для авторазметки. |
| **SAM 2** | `sam2` 1.1.0 | Apache-2.0 | [repo](https://github.com/facebookresearch/sam2) | Маски и **видео-пропагация** по клику или box. |
| **SAM 3 / SAM 3.1** | `sam3` 0.1.4. SAM 3.1 «Object Multiplex» вышел 2026-03-27 | **SAM License** (собственная лицензия Meta от 19.11.2025): роялти-фри, разрешает использование и модификацию, есть запреты (ITAR/военное), требуется упоминание в публикациях. Это не OSI-лицензия. Веса выдаются по запросу на HF | [repo](https://github.com/facebookresearch/sam3), [paper 2511.16719](https://arxiv.org/abs/2511.16719v1), [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html) | Текстовый промпт «horse» → детекция, сегментация и **трекинг в видео**. Лучший кандидат для автоматической разметки bbox и масок на реальных CCTV-видео. |

**AGPL-3.0 (Ultralytics) на практике.**
- Учебное исследование, публикация кода и диплом лицензии не нарушают.
- Ограничения начинаются, если система станет продуктом или сетевым сервисом, например SaaS для конюшен. Тогда исходный код приложения нужно открыть под AGPL или купить Enterprise-лицензию Ultralytics ([ultralytics.com/license](https://www.ultralytics.com/license), ссылка из README). Так же это формулирует и README RF-DETR: «using them in a commercial product or service, including one users reach over a network, means open-sourcing your application code under AGPL-3.0 or buying a commercial license».
- Распространяется ли AGPL на собственные дообученные веса, официально по тексту лицензии Ultralytics я не проверял (**не проверено**). Ultralytics фактически требует Enterprise для коммерческого использования моделей.
- Рекомендация **[ИНЖЕНЕРНАЯ ОЦЕНКА]**: держать пайплайн данных (NOCTALO-22, YOLO-формат меток) независимым от фреймворка и параллельно проверять одну Apache-модель (RF-DETR или MMPose RTMPose), чтобы в будущем не зависеть от AGPL.

### 1.2 2D-поза животных

| Модель | Данные и точки | Лицензия | Ссылка | Лошади? | Тип |
|---|---|---|---|---|---|
| **MMPose: HRNet-w32/w48 на AP-10K** | AP-10K, 17 точек. AP 0.722 (w32) / 0.728 (w48) на AP-10K val | Код Apache-2.0. Датасет AP-10K CC-BY-4.0 | [config/ckpt w32](https://download.openmmlab.com/mmpose/animal/hrnet/hrnet_w32_ap10k_256x256-18aac840_20211029.pth), [md](https://github.com/open-mmlab/mmpose/blob/main/configs/animal_2d_keypoint/topdown_heatmap/ap10k/hrnet_ap10k.md), [AP-10K](https://github.com/superz678/ap-10k) | Да (в AP-10K есть Equidae) | top-down |
| **MMPose: RTMPose-m на AP-10K** | AP 0.722 | Apache-2.0 | [ckpt](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.pth), [md](https://github.com/open-mmlab/mmpose/blob/main/configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose_ap10k.md) | Да | top-down, SimCC, быстрая |
| **MMPose: HRNet на Animal-Pose** | 20 точек (eyes, ear bases, nose, throat, tailbase, **withers**, elbows, knees, paws). AP 0.740 (w32) | Apache-2.0 | [ckpt](https://download.openmmlab.com/mmpose/animal/hrnet/hrnet_w32_animalpose_256x256-1aa7f075_20210426.pth), [md](https://github.com/open-mmlab/mmpose/blob/main/configs/animal_2d_keypoint/topdown_heatmap/animalpose/hrnet_animalpose.md) | Да (horse — один из 5 классов) | top-down |
| **MMPose: HRNet на AnimalKingdom** | P3_mammals и др. | Apache-2.0 | [md](https://github.com/open-mmlab/mmpose/blob/main/configs/animal_2d_keypoint/topdown_heatmap/ak/hrnet_animalkingdom.md) | частично | top-down |
| **ViTPose++ (S/B/L/H)** | Совместно COCO+AIC+MPII+**AP-10K+APT-36K**+WholeBody, MoE-головы | Apache-2.0 (repo). Веса на OneDrive | [repo](https://github.com/ViTAE-Transformer/ViTPose), [paper 2212.04246](https://arxiv.org/abs/2212.04246v3) | Да (через AP-10K/APT-36K) | top-down |
| **DeepLabCut SuperAnimal-Quadruped** | 39 точек. Обучен на AwA-Pose, AnimalPose, AcinoSet, **Horse-30**, StanfordDogs, AP-10K, iRodent, APT-36K. DLC 3.x: `superanimal_quadruped_hrnetw32` (top-down + Faster R-CNN детектор), `superanimal_quadruped_dlcrnet` (TF, bottom-up) | Код DLC: **LGPL-3.0** (`deeplabcut` 3.0.3, 2026-11-27). **Веса: «Modified MIT», только academic/non-commercial**; для коммерции нужно обращаться к M. Mathis / EPFL TTO | [Model Zoo docs](https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html), [HF model card](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped), [paper Nat Commun 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880) | **Да, явно** (Horse-30) | top-down (HRNet) / bottom-up (DLCRNet) |
| **X-Pose (ex-UniPose), ECCV 2024** | Open-vocabulary keypoints по текстовому или визуальному промпту. Датасет UniKPT (1237 классов) | **Non-commercial research only** (IDEA license) | [repo](https://github.com/IDEA-Research/X-Pose), [paper 2310.08530](http://arxiv.org/abs/2310.08530) | Да (AP-10K входит в UniKPT) | end-to-end |
| **DLC FMPose3D** (`fmpose3d_animals`) | Монокулярный 3D-подъём поверх 2D | DLC (лицензию весов **не проверено**) | [Model Zoo docs](https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html) | — | 2D→3D |
| **Dessie** (KTH 2024): 3D-форма и поза лошади | Обучен на синтетике DessiePIPE | **не проверено** | [arXiv 2410.03438](https://arxiv.org/abs/2410.03438) | **Только лошади** | 3D |
| **AniMer / AniMer+** (2024–2025) | Поза и форма млекопитающих и птиц | **не проверено** | [AniMer](https://arxiv.org/html/2412.00837v2), [AniMer+](https://arxiv.org/html/2508.00298v1) | Да (млекопитающие) | 3D-меш |
| **Promptable Animal Pose Tracking Across Species** (arXiv 2608.04995, 2026) | Промптируемый трекинг поз животных | **не проверено** (прочитать не успел) | [arXiv](https://arxiv.org/pdf/2608.04995) | вероятно | — |
| **RF-DETR Keypoint (preview)** / **YOLO26-pose** | Только COCO-person | Apache / AGPL | см. 1.1 | Нет (голову учить заново) | single-stage |

Замечания о поддержке:
- MMPose стоит на месте: последний релиз `mmpose` 1.3.2 вышел 2024-07-12, `mmaction2` 1.2.0 — 2023-10-12. Веса и конфиги рабочие, но под свежие PyTorch и CUDA, вероятно, придётся пинить версии (**ИНЖЕНЕРНАЯ ОЦЕНКА**).
- DLC 3.x активно развивается.

#### Соответствие точек NOCTALO-22 и готовых моделей

NOCTALO-22 = AP-10K (17) + `l_ear, r_ear, withers, croup, tail_tip`.

Порядок AP-10K проверен по [mmpose/configs/_base_/datasets/ap10k.py](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py):
`0 L_Eye, 1 R_Eye, 2 Nose, 3 Neck, 4 Root_of_tail, 5 L_Shoulder, 6 L_Elbow, 7 L_F_Paw, 8 R_Shoulder, 9 R_Elbow, 10 R_F_Paw, 11 L_Hip, 12 L_Knee, 13 L_B_Paw, 14 R_Hip, 15 R_Knee, 16 R_B_Paw`.

| NOCTALO-22 | AP-10K (MMPose, ViTPose++) | Animal-Pose (20) | SuperAnimal-Quadruped (39) |
|---|---|---|---|
| 0–16 (AP-10K) | **1:1, тот же порядок** | eyes, nose → 1:1; `TailBase`→root_of_tail; `*_Elbow`/`*_Knee`/`*_Paw` — семантика «локоть/колено» у Animal-Pose отличается, проверить визуально; плеча и бедра нет | `left_eye/right_eye`, `nose`, `tail_base`→root_of_tail, `*_paw`→paws; `neck_base`/`neck_end`→neck (что из них «Neck» AP-10K — проверить); `front_*_thai`/`front_*_knee`/`back_*_thai`/`back_*_knee` → shoulder/elbow/hip/knee **приблизительно** |
| 17 l_ear, 18 r_ear | нет | `L_EarBase`, `R_EarBase` (если ear в NOCTALO = основание уха) | `left_earbase/left_earend` (выбрать согласно определению в NOCTALO) |
| 19 withers | нет | **`Withers`** | ≈ `back_base` (**не проверено**, проверить по схеме SuperAnimal) |
| 20 croup | нет | нет | ≈ `back_end` (**не проверено**) |
| 21 tail_tip | нет | нет | **`tail_end`** |

Названия 39 точек SuperAnimal проверены по [superanimal_quadruped.yaml](https://github.com/DeepLabCut/DeepLabCut/blob/main/deeplabcut/modelzoo/project_configs/superanimal_quadruped.yaml). Точное анатомическое определение каждой точки (например, `back_base` = холка?) нужно сверить по [схеме keypoint guide](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped) на 10–20 реальных кадрах.

**Вывод [ИНЖЕНЕРНАЯ ОЦЕНКА].**
- AP-10K-модели (HRNet, RTMPose, ViTPose++) дают 17 из 22 точек «бесплатно», и их голову можно инициализировать напрямую.
- SuperAnimal-Quadruped покрывает почти все 22 точки (включая tail_end и уши), поэтому это лучший готовый «учитель» для псевдоразметки реальных кадров. Ограничение: лицензия весов только некоммерческая.

### 1.3 Поведение

| Модель | Вход | Лицензия | Ссылка | Применение здесь |
|---|---|---|---|---|
| **PoseC3D, ST-GCN/ST-GCN++, CTR-GCN** в **pyskl** | Скелет (heatmap-volume или граф) | Apache-2.0 | [pyskl](https://github.com/kennymckormick/pyskl) | Классификатор состояний по последовательности 22 точек. Граф скелета лошади надо задать самому. Легко, быстро, не зависит от вида шерсти. |
| То же в **MMAction2** | — | Apache-2.0, последний релиз 1.2.0 (2023-10) | [mmaction2](https://github.com/open-mmlab/mmaction2) | Альтернатива pyskl. |
| **VideoMAE V2** | RGB-клипы | Код MIT. Доступ к весам (форма запроса?) **не проверено** | [repo](https://github.com/OpenGVLab/VideoMAEv2) | Frozen-фичи + linear probe как baseline. |
| **InternVideo2** | RGB (+текст) | Код Apache-2.0. Лицензия весов **не проверено** | [repo](https://github.com/OpenGVLab/InternVideo) | Тяжёлая, только для сравнения. |
| **V-JEPA 2** (2025-06-25) / **V-JEPA 2.1** (2026-03-16) | RGB-клипы, ViT-g и др. Прямые ссылки на чекпойнты `dl.fbaipublicfiles.com` | **MIT** | [repo](https://github.com/facebookresearch/vjepa2), [paper 2506.09985](https://arxiv.org/html/2506.09985v1), [блог](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) | Самый удобный по лицензии video-FM. V-JEPA 2.1 даёт временно согласованные dense-фичи. Сравнить с pose→PoseC3D на тех же сегментах. |

Контекст: Martin-Cirera et al. 2024 (Biosystems Eng. 242) использовали 9 точек HRNet-32 и transformer/LSTM при 2 fps. Скелетный путь — проверенная база для боксов. Видео-FM стоит рассматривать как контроль: может ли RGB без позы различать feeding и foraging лучше (**ИНЖЕНЕРНАЯ ОЦЕНКА**).

### 1.4 Сводная таблица

| Задача | Модель | Веса | Лицензия | Лошадь | TD/BU | Ожидаемая роль в проекте |
|---|---|---|---|---|---|---|
| Детекция лошади | YOLO26 det (COCO) | авто через `ultralytics` | AGPL-3.0 | класс `horse` в COCO | — | Быстрый детектор; дообучить на синтетике и реальных кадрах |
| Детекция лошади | RF-DETR N/S/M/L | `pip install rfdetr` | Apache-2.0 | класс `horse` в COCO | — | Apache-детектор, DINOv2 переносится в новый домен лучше (ожидаемо, **не проверено на CCTV**) |
| Детекция/сегм./трек, авторазметка | SAM 3 / 3.1 | HF по запросу | SAM License | текстовый промпт | — | Офлайн-авторазметка bbox и масок на реальном видео; маски для оценки и аугментаций |
| Видео-маски | SAM 2 | repo | Apache-2.0 | промпт box/point | — | Пропагация масок, если SAM 3 недоступен |
| Zero-shot det | Grounding DINO 1.0 / OWLv2 / Florence-2 | repo / HF | Apache / Apache* / MIT* | текст | — | Второе мнение для авторазметки (ансамбль) |
| Поза 17 точек | RTMPose-m AP-10K / HRNet-w32 AP-10K | openmmlab | Apache-2.0 | да | TD | Инициализация головы под первые 17 точек NOCTALO; baseline на реальном val |
| Поза 17 точек | ViTPose++-B/L | OneDrive | Apache-2.0 | да | TD | Сильный бэкбон для top-down модели, которую дообучать |
| Поза 39 точек | SuperAnimal-Quadruped HRNet-w32 | DLC Model Zoo | веса NC | **да (Horse-30)** | TD | **Учитель для псевдоразметки** реальных кадров, zero-shot baseline |
| Open-vocab KP | X-Pose | OpenXLab | NC | да | E2E | Только эксперимент или учитель |
| Поза single-stage | YOLO26-pose / RF-DETR Keypoint | — | AGPL / Apache | нет (COCO-person) | BU/single-stage | Текущий пайплайн; голова учится с нуля → нужна синтетика |
| Поведение (скелет) | PoseC3D / ST-GCN++ (pyskl) | — | Apache-2.0 | граф задаётся сам | — | Основной классификатор time budget |
| Поведение (RGB) | V-JEPA 2/2.1, VideoMAE V2 | fbaipublicfiles / repo | MIT / MIT* | — | — | Сравнительный baseline (frozen + probe) |

\* — лицензию весов отдельно не перепроверял.

---

## Часть 2. Синтетика и реальные данные: что известно

### 2.1 Сводка доказательств

| Работа | Задача | Схема | Ключевые цифры (проверены по тексту статьи) | Вывод |
|---|---|---|---|---|
| **Mu et al., CVPR 2020**, «Learning from Synthetic Animals» ([arXiv 1912.08265](https://arxiv.org/pdf/1912.08265)) | 2D-поза, лошадь/тигр (TigDog) | 10k синтетических кадров на животное (5k с рандомной текстурой + 5k с исходной). CC-SSL = псевдометки на немаркированных реальных кадрах | Лошадь, PCK@0.05 (mean): **Syn only 25.33**, CycleGAN 51.86, BDL 62.33, CyCADA 55.57, **CC-SSL 70.77** (без реальных меток), **Real 78.98**, **CC-SSL-R (CC-SSL + дообучение на реальных метках) 82.43** | Чистая синтетика даёт мало (это и есть ваша ситуация: 0.022 mAP). Решающий шаг — **самообучение на немаркированном реальном видео**. Синтетика + реальные метки дают +3.5 PCK к real-only. |
| **Jiang et al., 2022** «Prior-Aware Synthetic Data to the Rescue» ([arXiv 2208.13944](https://arxiv.org/abs/2208.13944v1), BMVC 2022 по [странице BMVC](https://bmvc2022.mpi-inf.mpg.de/868)) | 2D-поза зебры | **Смешанный** обучающий набор (real + synthetic), ImageNet init; стилизация синтетики (StyTr²) | HRNet-w32, Zebra-300 PCK@0.05: 99 real → **78.7**; 99 real + 3K synth → **92.4**; + 5K synth → 91.6. При 8K real: 91.4 → 93.8 (+3K) / 94.2 (+5K). Без зебр: 78.3 → 88.2 / 90.2. Удаление pose-prior, стилизации или широкого сэмплинга поз: до 88.0. «Менее ~100 реальных изображений — неудовлетворительно» | Режим **~100 real + несколько тысяч synth в одном наборе** (≈1:30–1:50) — сильный выигрыш. Разнообразие поз (prior) и стилизация важны. |
| **Bonetto & Ahmad 2024, ZebraPose** ([arXiv 2408.10831](https://arxiv.org/abs/2408.10831v1)) | Детекция + 2D-поза зебры | Только синтетика (~18–29K кадров) vs real; scratch vs MAE-pretrain | ViTPose+-S scratch, Zebra-300 PCK@0.05: real A10 0.372, **synth 0.466**, synth (filtered kp) 0.608. С MAE-pretrain: real A10 0.753, real A36 0.849, synth 0.527, **synth + 99 real 0.757** (scratch 0.750). Детекция YOLOv5s mAP50: synth в среднем 0.514 vs real 0.617; на обычных фото synth хуже (0.268 vs 0.740) | **Предобучение на реальных данных даёт больше, чем синтетика.** Синтетика + 99 реальных кадров ≈ уровень pretrained real. Синтетика помогает на «необычных» ракурсах (у них аэро), у вас это сверху и из угла. |
| **Dessie (Li et al., 2024)** ([arXiv 2410.03438](https://arxiv.org/html/2410.03438v1)) | 3D-лошадь | Дообучение на 150 real, **батчи 1:1 synth:real** | Synthetic-only PCK@0.1: 75.43 (AnimalPose), 70.97 (MagicPony) | Единственный найденный явный пример соотношения в батче для лошадей: **1:1**. Обоснования выбора нет. |
| **Ebadi et al., PeopleSansPeople 2021** ([arXiv 2112.09290](https://arxiv.org/abs/2112.09290)) | Keypoint R-CNN, человек | **Synthetic pretrain → fine-tune** на подмножествах COCO | Keypoint AP: 641 real: scratch 6.40 / ImageNet 21.90 / synth 49k 39.63 / **synth 245k 44.43** / 490k 42.93. 6 411 real: 37.30 / 44.20 / … / **52.70**. 32 057: 55.80 / 57.50 / **60.37**. Full 64 115: 62.00 / 62.40 / **63.47** | **Выигрыш от синтетики падает с ростом real** (+22.5 AP к ImageNet при 641 real, +1 AP при полном COCO). Нужны **десятки-сотни тысяч** синтетических кадров. 4.9k synth почти бесполезны (23.8 vs 21.9). |
| **Nowruzi et al. 2019** ([arXiv 1907.07061](https://arxiv.org/abs/1907.07061v1)) | Детекция (люди, машины) | Mixed vs pretrain + fine-tune, 2.5/5/10 % real | При 10 % real смешанное обучение для людей может догнать или превзойти 100 % real (P4B+KC precision 0.425 vs 0.390). Fine-tuning заметно поднимает recall (7D+BDD person 0.087 → 0.139). Рост от 2.5 → 5 → 10 % real монотонный | **Разнообразие важнее фотореализма**; pretrain+fine-tune стабильнее; synthetic-only обобщается плохо. |
| **Tremblay et al., CVPRW 2018** ([arXiv 1804.06516](https://arxiv.org/abs/1804.06516)) | Детекция машин KITTI | Domain randomization (DR) → fine-tune на real | DR + fine-tune на 6 000 real: **98.5 AP@0.5**, на 2.1 % лучше real-only | DR + дообучение лучше, чем только real, даже при большом объёме real. |
| **Varol et al., CVPR 2017, SURREAL** ([CVF pdf](https://openaccess.thecvf.com/content_cvpr_2017/papers/Varol_Learning_From_Synthetic_CVPR_2017_paper.pdf)) | Сегментация частей тела | Synth pretrain → real fine-tune | Human3.6M IOU: real 49.61, synth 46.35, **synth→real 57.07**. FSP: real 28.77, synth 40.10, **synth→real 59.58** (fine-tune на 2 субъектах) | Классический результат: **предобучение на синтетике + дообучение на малом real** лучше, чем каждый источник по отдельности. |
| **Wood et al., ICCV 2021**, «Fake It Till You Make It» ([arXiv 2109.15102](https://arxiv.org/abs/2109.15102)) | Лицевые landmarks, парсинг | **Только синтетика**, 100k рендеров (48 ч на 150 GPU) | 300W NME Common: synth **3.09** vs real 3.37. Без аугментаций **4.25**, только appearance-аугментации 3.93. Без «label adaptation» 5.61. Насыщение примерно на 100k изображений | **Аугментации — самый важный компонент** (сильнее, чем hair/clothing). Нужна адаптация определений меток (синтетическая точка ≠ точка аннотатора). |
| **Black et al., CVPR 2023, BEDLAM** ([CVF pdf](https://openaccess.thecvf.com/content/CVPR2023/papers/Black_BEDLAM_A_Synthetic_Dataset_of_Bodies_Exhibiting_Detailed_Lifelike_Animated_CVPR_2023_paper.pdf)) | 3D-тело человека | Synthetic only vs + fine-tune; доля данных; инициализация | 3DPW PA-MPJPE: synth-only 46.6 ≈ real 46.4; + 3DPW fine-tune 43.0. Доля BEDLAM 5 % → 100 %: 54.0 → 50.5 (монотонно). **Инициализация: scratch 61.8, ImageNet 51.8, COCO-pose 47.4** | Синтетика может заменить real, но **только с бэкбоном, предобученным на реальных позах** (COCO). Больше синтетики — лучше, без явного плато. |
| Hinterstoisser et al., ICCVW 2019 ([CVF](https://openaccess.thecvf.com/content_ICCVW_2019/html/R6D/Hinterstoisser_An_Annotation_Saved_is_an_Annotation_Earned_Using_Fully_Synthetic_ICCVW_2019_paper.html)) | Детекция объектов | Чисто синтетическое обучение по curriculum | цифры **не проверены** (fetch-квота) | Упоминаю как источник идеи curriculum. |
| Seib et al. 2020, обзор ([arXiv 2007.08781](https://arxiv.org/abs/2007.08781)) | Обзор mixing real+synthetic | — | выводы **не проверены** | — |
| Bonetto et al., ECMR 2023, зебры с дрона ([arXiv 2305.00432](https://arxiv.org/abs/2305.00432v1)) | Детекция | synth + немного real | цифры **не проверены** | — |
| AP-CAP 2025 ([arXiv 2504.00394](https://arxiv.org/abs/2504.00394)) | Генеративная (диффузионная) синтетика для позы животных | — | **не проверено** | Альтернатива рендеру: контролируемая генерация. |

### 2.2 Обобщение: что работает

1. **[ДОКАЗАНО] Чистая синтетика почти никогда не закрывает разрыв без реальных данных или самообучения.** Примеры: Mu 2020 (лошадь 25 PCK synth-only против 79 real), ZebraPose (детекция на обычных фото 0.27 против 0.74). Исключения (Wood 2021, BEDLAM) требовали ~100k+ очень разнообразных рендеров, сильных аугментаций и предобученного на реальных позах бэкбона. **Ваш результат (900 кадров, 0.022 mAP на real) ожидаем и не означает, что NOCTALO «не работает».**
2. **[ДОКАЗАНО] Объём синтетики.** Отдача заметна от ~10⁴ кадров. PeopleSansPeople: 4.9k ≈ ImageNet, 49k → большой выигрыш, 245k ≈ плато при 641 real. Wood: плато около 100k. Mu: 10k на вид. Jiang: 3–5k помогают при сильном prior поз. **900 кадров на 1–2 порядка меньше, чем в любой успешной работе.**
3. **[ДОКАЗАНО] Самое ценное — правильная инициализация бэкбона реальными позами** (BEDLAM: COCO-pose против ImageNet; ZebraPose: MAE-pretrain даёт real +0.38 PCK). Для вас лучшая инициализация — **AP-10K/ViTPose++/SuperAnimal**: в них уже есть лошади.
4. **[ДОКАЗАНО] Предобучение на синтетике → дообучение на real** (Varol, Tremblay, PeopleSansPeople, Nowruzi) и **смешанный набор** (Jiang, ZebraPose synth+99 real, Dessie 1:1) обе работают. Прямого и корректного сравнения «mixed vs fine-tune» на позе животных я не нашёл. Nowruzi: fine-tune даёт больше recall, mixed — иногда больше precision.
5. **[ДОКАЗАНО] Выигрыш от синтетики убывает с ростом real.** Около 100–1000 real кадров он большой, при десятках тысяч — единицы процентов (PeopleSansPeople, Jiang 8K real: +2.4–2.8 PCK).
6. **[ДОКАЗАНО] Разнообразие поз и сцен и аугментации важнее фотореализма** (Nowruzi; Wood: аугментации — главный фактор; Jiang: pose prior + стилизация).
7. **[ДОКАЗАНО] Немаркированное реальное видео + псевдометки** (CC-SSL) дают больше, чем любая DA-переделка изображений (Mu: 70.8 против 52–62).
8. **[НЕ НАЙДЕНО]** Систематического исследования «оптимальная доля синтетики в батче» для позы. Конкретные пропорции ниже — инженерная оценка, опирающаяся на эти тренды.

---

## Часть 3. Рецепты для проекта

### 3.0 Общие решения (для всех стадий)

**Архитектура: top-down [ИНЖЕНЕРНАЯ ОЦЕНКА, частично ДОКАЗАНО].**
- В боксе одна лошадь, поэтому главная ошибка bottom-up (группировка) не нужна.
- Top-down при 2.8 мм объективе и 1080p–4MP даёт лошадь 200–600 px. Кроп 256×256 / 384×288 сохраняет разрешение ушей и хвоста, а YOLO-pose на 640 полного кадра его теряет.
- Готовые лошадиные веса (AP-10K, ViTPose++, SuperAnimal) все top-down.
- ZebraPose и SuperAnimal используют ту же схему: детектор + top-down поза.
- Итог: детектор (YOLO26 / RF-DETR, класс `horse`, дообученный) → поза (RTMPose-m или ViTPose++-B на AP-10K, голова расширена до 22 точек).
- YOLO26-pose оставить как single-stage baseline и для сравнения в отчёте.

**Расширение головы до 22 точек.** Каналы 0–16 скопировать из AP-10K-чекпойнта (порядок совпадает), каналы 17–21 инициализировать случайно (или из SuperAnimal через дистилляцию, см. ниже). Flip-пары: `(0,1),(5,8),(6,9),(7,10),(11,14),(12,15),(13,16),(17,18)`.

**Сразу исправить детекцию.** 39.5 % детекции на real ограничивает все метрики позы. Готовый COCO-детектор (`horse`) или SAM 3 с промптом «horse» должны давать гораздо выше на дневных кадрах (**не проверено** на ваших 76 кадрах, это первый эксперимент). На IR-ночи и с попоной (rug) потребуется дообучение.

**Объём рендера [ИНЖЕНЕРНАЯ ОЦЕНКА].**
- Цель — **10–30k** уникальных рендеров сначала, **50k+** при наличии GPU-рендера.
- Это ~110–330 ч при 40 с/кадр на M4. Варианты: Cycles на NVIDIA (OptiX), меньше samples + denoiser, Eevee для части кадров.
- Дешёвый множитель: каждый рендер выводить в 3–5 вариантах постобработки (деградации, кропы, окклюзии) без повторного рендера.
- Приоритет разнообразия: поз больше, чем 43+14 (интерполяция между позами, случайные суставные углы в пределах анатомии, как VAE-prior у Jiang); ракурсы камеры как у реальных CCTV (высоко, в углу, сверху); попоны; лежание на боку и груди; частичная окклюзия стеной и кормушкой.

**CCTV-аугментации (онлайн, к синтетике и к real) [ИНЖЕНЕРНАЯ ОЦЕНКА, мотивировано Wood 2021].**
- Перекодирование H.264/H.265 на случайном CRF/битрейте (блочность, «мыло» в движении).
- Downscale→upscale.
- Gaussian/Poisson шум, сильнее в IR.
- Motion blur.
- Barrel distortion (k1 случайно в диапазоне ваших объективов).
- Гамма и контраст, перевод в grayscale с вероятностью ~0.3–0.5 (IR-режим), IR-засветка вблизи камеры (виньетка, hot spot).
- Наложение timestamp OSD-текста.
- Random erasing / cutout (окклюзии).
- Масштаб и поворот ±30°, flip с перестановкой пар.
- Стилизация синтетики под реальные кадры (AdaIN / StyTr² по Jiang) — опциональный эксперимент.

**Разбиение для оценки (обязательно) [ИНЖЕНЕРНАЯ ОЦЕНКА / стандартная практика].**
- **Test = невиданные лошади И невиданные камеры/конюшни.** Минимум отдельные срезы «новая лошадь, известная камера», «новая камера», «ночь IR», «попона».
- Никогда не делить случайно по кадрам одного видео: соседние кадры почти идентичны, получится утечка.
- Внутри видео брать кадры с шагом ≥ 5–10 с или кластеризовать по внешнему виду.
- Метрики: PCK@0.05/0.1 (нормировка по диагонали bbox), OKS-AP с собственными sigma для 22 точек (sigma для ear/tail_tip больше), детекция AP50, отдельно по точкам и по условиям (день/ночь, стоит/лежит).
- Синтетический val — только для отладки, решения принимать по real val.
- Зафиксировать **real test (≥150–300 кадров, ≥3 камеры, ≥5 лошадей)** до любых экспериментов и не трогать его.

### 3.1 Стадия A — 0 реальных размеченных кадров (только 76 для теста)

Используйте 76 кадров **только как test**.

1. **Zero-shot baseline [ИНЖЕНЕРНАЯ ОЦЕНКА].** SAM 3 / COCO-детектор → SuperAnimal-Quadruped HRNet-w32 и RTMPose AP-10K. Посчитать PCK на 76 кадрах по общим точкам. Скорее всего, это уже лучше 0.263 PCK@0.1 (**не проверено**).
2. **Модель.** Top-down ViTPose++-B или RTMPose-m (инициализация AP-10K) + голова на 22 точки.
3. **Данные.** 10–30k NOCTALO-рендеров + **реальные публичные лошади** (AP-10K Equidae, Animal-Pose horse, Horse-30/Horse-10) с маской потерь для отсутствующих точек. Тогда модель видит реальную текстуру шерсти, это компенсирует отсутствие своих меток.
   - Батч: ~50 % NOCTALO, ~50 % публичных реальных лошадей.
   - Это **[ИНЖЕНЕРНАЯ ОЦЕНКА]** по аналогии с Dessie (1:1) и с выводом BEDLAM/ZebraPose о пользе real-pretrain.
4. **Самообучение на немаркированном реальном CCTV-видео [ДОКАЗАНО как метод: Mu 2020 CC-SSL].**
   - Прогнать учителя (ансамбль: ваша модель + SuperAnimal + AP-10K-модель) по тысячам кадров с ваших камер.
   - Оставить точки с высокой уверенностью, согласием учителей и **временной согласованностью** (сглаживание по треку, отклонение от медианы ≤ порога).
   - Дообучить: батч ~1:1 синтетика+публичные / псевдо-real. 2–3 раунда, порог уверенности повышать с раундами.
   - Внимание: SuperAnimal-веса некоммерческие, их псевдометки тоже стоит считать «некоммерческими» (**ИНЖЕНЕРНАЯ ОЦЕНКА**, не юридическая консультация).
5. **Детектор.** Дообучить YOLO26/RF-DETR с COCO-весов на NOCTALO + SAM3-псевдобоксах реальных кадров.

### 3.2 Стадия B — ~100 реальных размеченных кадров

- Это режим Jiang 2022 (99 real + 3–5K synth → +14 PCK) и ZebraPose (synth + 99 real ≈ pretrained real). **[ДОКАЗАНО для зебр, перенос на лошадей — оценка]**
- Делить так: ~70 train / ~30 val. Test остаётся отдельным.
- **Схема (рекомендую mixed с самого начала):**
  - инициализация из модели стадии A (уже видела NOCTALO и псевдо-real);
  - один набор: real ×(oversample) + synth + псевдо-real;
  - в батче **~25 % real (oversample 100 кадров), ~50 % synth, ~25 % псевдо-real**.
  - При 64 кадрах в батче это ~16 реальных кадров, то есть каждый реальный кадр повторяется очень часто. Нужны сильные аугментации и early stopping по real val.
  - Соотношение **[ИНЖЕНЕРНАЯ ОЦЕНКА]**: в литературе фиксированного оптимума нет. Dessie использует 1:1. Jiang фактически ~1:30–1:50 без oversampling. Стоит провести 3 прогона: real-доля в батче 10 / 25 / 50 %.
- **Альтернатива (для сравнения в отчёте):** pretrain на synth+псевдо → fine-tune на 100 real с низким LR (×0.1) и replay 30–50 % synth, чтобы избежать забывания.
- Рендер: 10–30k.
- Активное обучение: следующие 400 кадров выбирать среди кадров с наибольшим разногласием учителей и временной нестабильностью, по всем камерам, лошадям и ночи.

### 3.3 Стадия C — ~500 реальных кадров

- Синтетика ещё полезна, но выигрыш уменьшается (PeopleSansPeople: при 6.4k real +8.5 AP к ImageNet-init; при 500 — промежуточный режим между 641 и 6411, где выигрыш большой). **[ДОКАЗАНО для людей]**
- Схема: pretrain (synth + публичные лошади + псевдо-real) → **mixed fine-tune**, в батче **~50 % real, ~35 % synth, ~15 % псевдо-real**. **[ИНЖЕНЕРНАЯ ОЦЕНКА]**
- Рендер: 30–50k. Рендерить прицельно под ошибки модели на real val: позы и ракурсы, где PCK низкий (лежание, голова в кормушке, ночь).
- Начать обучать классификатор поведения (PoseC3D/ST-GCN++) на треках поз. Для поведения нужна отдельная разметка интервалов видео, а не кадров.

### 3.4 Стадия D — ~2000+ реальных кадров

- Real доминирует. Синтетика как регуляризатор и источник редких поз. **[ДОКАЗАНО: PeopleSansPeople +1…+4.6 AP при 32–64k; Jiang 8K real +2.4–2.8 PCK]**
- Схема: инициализация из лучшей модели C → fine-tune, в батче **~70–80 % real, ~20–30 % synth**. Синтетику можно ограничить «трудными» классами поз и IR. **[ИНЖЕНЕРНАЯ ОЦЕНКА]**
- Новые рендеры не нужны, кроме прицельных. Важнее разметить больше камер, лошадей и попон.
- Ablation для отчёта: (i) только real, (ii) real + synth, (iii) synth-pretrain → real. Строить кривую PCK против числа real-кадров (25/50/100/250/500/1000/2000) с синтетикой и без. Это будет ваш собственный аналог кривой PeopleSansPeople для лошадей в CCTV.

### 3.5 Расписание и гиперпараметры (стартовые значения) [ИНЖЕНЕРНАЯ ОЦЕНКА]

| Параметр | Значение |
|---|---|
| Input top-down | 256×256 (RTMPose/HRNet) или 256×192 → 384×288 для ушей и хвоста |
| Оптимизатор | AdamW, lr 5e-4 (голова) / 5e-5…1e-4 (бэкбон), layer-wise decay для ViT 0.75 |
| Pretrain (synth + публичные + псевдо) | 100–210 эпох (как в конфигах MMPose 210e), cosine |
| Fine-tune | 30–60 эпох, lr ×0.1, early stop по real val PCK@0.1 |
| Curriculum | первые ~20 % эпох — мягкие аугментации, потом сильные CCTV-деградации; доля real/псевдо-real в батче растёт к концу |
| Sampler | `WeightedRandomSampler` / два DataLoader с фиксированной долей источника в батче |
| Потери | маска для отсутствующих точек (публичные датасеты без withers/croup/tail_tip); visibility из truth JSON для синтетики |
| Поведение | PoseC3D / ST-GCN++, окна 4–8 с при 2–5 fps (Martin-Cirera: 2 fps), split по лошадям |

### 3.6 Что проверить первым (порядок экспериментов)

1. Zero-shot SuperAnimal и AP-10K RTMPose на 76 реальных кадрах, с bbox от SAM 3 / COCO-детектора. Это отделит ошибку детекции от ошибки позы.
2. Тот же top-down с NOCTALO 900 кадров + публичные лошади. Сравнить с YOLO26-pose (тот же test).
3. Увеличить рендер до 10k, добавить CCTV-аугментации. Кривая PCK против числа синтетических кадров (1k/3k/10k).
4. Раунд псевдоразметки реального видео (CC-SSL-подобно).
5. Разметить 100 real (активный выбор), прогнать рецепт B с 3 соотношениями в батче.

---

## Источники (проверены 2026-12-10)

Модели и код: [ultralytics](https://github.com/ultralytics/ultralytics) · [YOLO26 docs](https://docs.ultralytics.com/models/yolo26) · [YOLO26 paper](https://arxiv.org/abs/2606.03748) · [rf-detr](https://github.com/roboflow/rf-detr) · [RT-DETR](https://github.com/lyuwenyu/RT-DETR) · [D-FINE](https://github.com/Peterande/D-FINE) · [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) · [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) · [Grounding DINO 1.5 API](https://github.com/idea-research/grounding-dino-1.5-api) · [DINO-X API](https://github.com/idea-research/dino-x-api) · [OWLv2 paper](https://arxiv.org/abs/2306.09683v3) · [YOLO-World](https://github.com/AILab-CVC/YOLO-World) · [YOLOE](https://github.com/THU-MIG/yoloe) · [Florence-2 HF](https://huggingface.co/microsoft/Florence-2-large/commits/main/LICENSE) · [SAM 2](https://github.com/facebookresearch/sam2) · [SAM 3](https://github.com/facebookresearch/sam3) · [SAM 3 paper](https://arxiv.org/abs/2511.16719v1) · [MMPose](https://github.com/open-mmlab/mmpose) · [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) · [ViTPose++ paper](https://arxiv.org/abs/2212.04246v3) · [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) · [DLC Model Zoo](https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html) · [SuperAnimal-Quadruped card](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped) · [SuperAnimal paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880) · [X-Pose](https://github.com/IDEA-Research/X-Pose) · [AP-10K](https://github.com/superz678/ap-10k) · [pyskl](https://github.com/kennymckormick/pyskl) · [MMAction2](https://github.com/open-mmlab/mmaction2) · [VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2) · [InternVideo](https://github.com/OpenGVLab/InternVideo) · [V-JEPA 2](https://github.com/facebookresearch/vjepa2) · [V-JEPA 2 paper](https://arxiv.org/html/2506.09985v1).

Статьи про синтетику: [Mu 2020](https://arxiv.org/pdf/1912.08265) · [Jiang 2022](https://arxiv.org/abs/2208.13944v1) · [ZebraPose 2024](https://arxiv.org/abs/2408.10831v1) · [Dessie 2024](https://arxiv.org/abs/2410.03438) · [PeopleSansPeople](https://arxiv.org/abs/2112.09290) · [Nowruzi 2019](https://arxiv.org/abs/1907.07061v1) · [Tremblay 2018](https://arxiv.org/abs/1804.06516) · [Varol 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Varol_Learning_From_Synthetic_CVPR_2017_paper.pdf) · [Wood 2021](https://arxiv.org/abs/2109.15102) · [BEDLAM 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Black_BEDLAM_A_Synthetic_Dataset_of_Bodies_Exhibiting_Detailed_Lifelike_Animated_CVPR_2023_paper.pdf) · [Hinterstoisser 2019](https://openaccess.thecvf.com/content_ICCVW_2019/html/R6D/Hinterstoisser_An_Annotation_Saved_is_an_Annotation_Earned_Using_Fully_Synthetic_ICCVW_2019_paper.html) · [Seib 2020](https://arxiv.org/abs/2007.08781) · [Bonetto 2023](https://arxiv.org/abs/2305.00432v1) · [AP-CAP 2025](https://arxiv.org/abs/2504.00394).
