# NOCTALO-22: синтетический датасет и модель позы лошади

Генератор (Blender/bpy) делает кадры денника с лошадью и разметкой 22 точек в формате YOLO pose; на них обучается yolo26s-pose. Python 3.13, `pip install -r requirements.txt`. Все команды запускаются из корня репозитория. Журнал версий генератора: docs/CHANGELOG.md; спецификация разметки: docs/noctalo-22-labelling-spec.md.

## Структура
- `src/` код генератора, разметки и проверок (nocta_synth.py, gen.py, variety.py, stalls.py, lighting.py, coats.py, fur.py, crops.py, series.py, poses2/, calib.py, check_*.py, make_plan.py)
- `scripts/` точки входа: run_v1.sh (датасет), finalize_v1.py (упаковка и проверки), run_train_v1.sh / train_v1.py (обучение), eval_v1.py (оценка), tools/ (контактные листы)
- `configs/` yaml датасетов (noctalo22-pose.yaml, noctalo22_real.yaml)
- `assets/` модель лошади и карты шерсти; `datasets/` датасеты (noctalo22_v1, noctalo22, archive/); `real/` реальные кадры, разметка, зоны камер; `runs/` результаты обучения; `docs/` документы и отчёты; `out/` исходники рендера v1 (не в git)

## Датасет v1 и модель одной командой
```bash
.venv/bin/python src/make_plan.py out/v1_plans 1000 1      # план балансировки
caffeinate -i scripts/run_v1.sh                            # 1000 кадров (можно прервать и продолжить)
CHECK_VIS=1 .venv/bin/python src/gen.py out/v1_seq 1 301 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --series all --fps 5
.venv/bin/python scripts/finalize_v1.py                    # datasets/noctalo22_v1, stats.md, checks.json
caffeinate -i scripts/run_train_v1.sh                      # обучение, runs/pose_v1 (фон, resume при сбое)
.venv/bin/python scripts/eval_v1.py runs/pose_v1/train/weights/best.pt runs/pose_v1/eval_best mps
```
## v0.9: CCTV profile (training data for real stall cameras)
```bash
.venv/bin/python src/make_plan.py out/v09_plans 1000 9 --profile cctv --chunk 100      # CCTV camera, IR ~42 %, behaviour quotas, val_iid / val_ood
.venv/bin/python src/gen.py out/v09/chunk_01 100 901 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --plan out/v09_plans/plan_01.json
.venv/bin/python src/gen.py out/v09_dry 60 901 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --dry 1 --plan out/v09_plans/plan_01.json   # geometry only, no render
.venv/bin/python scripts/tools/geom_stats.py out/v09/chunk_01 --fig out/v09_geom.png   # boxes vs real labels
.venv/bin/python scripts/tools/degrade_stats.py out/v09/chunk_01 --real real/images/val  # image statistics vs real (E5)
```
Every output folder gets `env_<seed>.json` (commit, versions). Details: docs/CHANGELOG.md, section 0.9.

Проверка проекции: `.venv/bin/python src/calib.py`. Отчёт первого обучения: runs/pose_v1/REPORT.md.

## v0.10: realistic stalls, lying poses, horse size (see docs/GENERATION.md)

```bash
.venv/bin/python src/make_plan.py out/v10_plans 1000 10 --profile cctv --chunk 100
.venv/bin/python src/gen.py out/v10/chunk_01 100 1001 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --plan out/v10_plans/plan_01.json
.venv/bin/python src/gen.py out/v10_series 1 1101 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --cctv 1 --series 6,7
.venv/bin/python scripts/pack_v09.py out/v10/packed out/v10/chunk_*
```
