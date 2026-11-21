# Аудит репозитория (2026-11-21)

Не git-репозиторий (до этапа 4 истории нет). Всего ~4,4 ГБ, из них .venv 1,8 ГБ, out 1,7 ГБ, assets 0,6 ГБ.
Окружение: Python 3.13.2, bpy 5.2.3, torch 2.15.0, ultralytics 8.4.208, numpy 2.5.4, opencv 5.0.0.93, pillow 13.0.0. Mac: M4, 16 ГБ.
Файлы разделов 7.2, 7.5, 7.5а в репозитории не найдены (в gpu-setup-guide.md нет раздела 7); правила обучения и оценки взяты из текста задания и models/s512_run1/REPORT.md.

## Скрипты (корень)

| Файл | Назначение | Используется сейчас |
|---|---|---|
| nocta_synth.py | библиотека: сцена, лошадь, камера, проекция, видимость, бокс, запись YOLO, клипы | да (ядро) |
| gen.py | генерация кадров и клипов, все флаги (--features, --clip, --pose-source, --crop-share) | да |
| calib.py | проверка проекции светящимися шарами | да |
| variety.py | камеры, объективы, материалы, масти, интерьер, свет | да |
| stalls.py | 25 шаблонов денника | да |
| lighting.py | пресеты света | да |
| coats.py, fur.py | масти, отметины, шерсть и пряди | да |
| crops.py | кадры с частично видимой лошадью | да |
| poses2/ (sampler, rig_map, base_poses, render*, diag, ...) | сэмплер поз; в gen.py нужны sampler.py и rig_map.py (+ их зависимости) | да (часть) |
| check_labels.py, check_vis.py, check_hair_bbox.py | проверки формата, видимости, бокса | да |
| crop_overlay.py | overlay для кадров с обрезкой | да |
| sheet.py, coat_sheet.py, fur_sheet.py, light_sheet.py, stall_sheet.py | контактные листы | вспомогательные |
| task4_render.py, stalltest.py, horsetest.py, mattest.py | разовые превью задач 3-7 | прототипы |
| run_pilot.py, pilot_stats.py | прогон пилота на 2000 кадров (ноябрь 13) | старое |
| compare_real.py | сравнение статистик с реальными кадрами | редко |
| noctalo22-pose.yaml | конфиг датасета (путь datasets/noctalo22) | да, нужен новый для v1 |
| noctalo-22-labelling-spec.md, gpu-setup-guide.md, README.md | документация | да |
| _backup_task4/, _backup_task6/ | копии gen.py/nocta_synth.py до правок | устарели |
| __pycache__, .DS_Store | кэш | мусор |

## Данные и веса

| Папка | Размер | Дата | Что это | Статус |
|---|---|---|---|---|
| assets/horse-rigged.blend | 584 МБ | 11-10 | модель лошади | нужна |
| assets/fur_maps | 4,8 МБ | 11-20 | карты шерсти (кэш запекания, пересоздаётся) | нужна (кэш) |
| real_val/ | 168 МБ | 11-14 | реальные кадры (137), разметка (annot*, labels), зоны, инструменты | нужна, не трогать |
| real_samples/ | 18 МБ | 11-11 | 4 реальных примера | старое, дубль real_val |
| models/s512_run1 | 50 МБ | 11-19 | веса последней обученной модели (best.pt, last.pt), отчёт | не удалять |
| datasets/noctalo22 | 66 МБ | 11-15 | датасет прошлого обучения (2000 train + 85 real val) | оставить (воспроизведение s512_run1) |
| out/pilot | 544 МБ | 11-14 | 2000 кадров пилота, на них обучена s512_run1 | оставить или заархивировать |
| out/t6 | 799 МБ | 11-21 | тесты задачи 6 (обрезка), в т.ч. .blend и markers | почти всё можно удалить |
| out/t1 | 81 МБ | 11-18 | проверка 25 шаблонов | можно удалить |
| out/val_syn300 | 83 МБ | 11-15 | 300 синтетических val (seed 50) для оценки | оставить, пока нет нового val |
| out/train_trial | 39 МБ | 11-10 | пробное обучение | удалить |
| out/stage1..6, smoke, s3_*, v7_test, cpu10, gpu10, clip_test, clip6, val11, rig, light, task4, coats_task3 и *_gen.log, *.jpg | ~150 МБ | 11-10..11-20 | прогоны и листы прототипов | удалить |
| out/test, out/pilot_run*.log | 0,7 МБ | 11-13 | старые тесты | удалить (лог пилота оставить в docs) |
| proto3, proto4 | 7 и 10 МБ | 11-19 | первые прототипы (30 кадров) | удалить |
| clips1 | 78 МБ | 11-11 | 14 клипов по одному на действие (проверка) | удалить после новых серий |
| poses2/out | часть 11 МБ | 11-20 | отчёты сэмплера поз | оставить отчёты, остальное удалить |
| .venv | 1,8 ГБ | 11-10 | окружение | оставить (в .gitignore) |

## Предлагаемая структура

src/ (nocta_synth, gen, variety, stalls, lighting, coats, fur, crops, poses2, calib, check_*), scripts/ (make_dataset.py, make_sequences.py, train.py, eval.py), configs/ (noctalo22.yaml, gen_v1.yaml), assets/, datasets/, real/ (из real_val), runs/ (из models), docs/ (spec, guide, отчёты), README.md, .gitignore, requirements.txt.

## Таблица решений (ждёт подтверждения)

| Файл или папка | Решение | Причина |
|---|---|---|
| nocta_synth.py, gen.py, variety.py, stalls.py, lighting.py, coats.py, fur.py, crops.py, poses2/*.py | перенести в src/ | текущий генератор |
| calib.py, check_labels.py, check_vis.py, check_hair_bbox.py, crop_overlay.py | перенести в src/ | проверки |
| sheet.py, *_sheet.py | перенести в scripts/tools/ | листы |
| run_pilot.py, pilot_stats.py, task4_render.py, stalltest.py, horsetest.py, mattest.py, compare_real.py | удалить (compare_real.py в scripts/tools/) | разовые прототипы |
| noctalo22-pose.yaml | перенести в configs/ | конфиг |
| README.md (42 КБ, журнал версий) | оставить в docs/CHANGELOG.md, новый README.md в корень | история нужна, README должен быть короче |
| noctalo-22-labelling-spec.md, gpu-setup-guide.md | перенести в docs/ | документы |
| assets/ | оставить | модель и карты |
| real_val/ | перенести в real/, не удалять | реальные кадры и разметка |
| real_samples/ | удалить | дубль real_val |
| models/s512_run1 | перенести в runs/s512_run1, не удалять | веса |
| datasets/noctalo22 | оставить | прошлый датасет |
| out/pilot, out/val_syn300 | перенести в datasets/archive/ | пригодятся |
| остальное в out/, proto3, proto4, clips1, _backup_task4, _backup_task6, __pycache__, .DS_Store | удалить | прототипы и старые прогоны |
| новое | .gitignore, requirements.txt, README.md, configs/gen_v1.yaml | нет |

## Статус

Уборка выполнена 2026-11-21 после подтверждения пользователя: код в src/ и scripts/, configs/, docs/, real/ (бывший real_val), runs/s512_run1 (бывший models/s512_run1), datasets/archive/ (out/pilot, out/val_syn300). Удалено: proto3, proto4, clips1, real_samples, _backup_*, разовые скрипты (run_pilot, pilot_stats, task4_render, stalltest, horsetest, mattest), остальное содержимое out/ кроме исходников датасета v1 (out/v1, out/v1_seq, out/v1_plans; их в таблице не было, оставлены). Проверено: calib.py (допуск 0,5 px), генерация 5 кадров, check_labels, клип.
