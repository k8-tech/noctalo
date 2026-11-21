# NOCTALO-22: быстрый старт (v1)

Python 3.13, `pip install -r requirements.txt`. Подробный журнал версий генератора: README.md.

1. План балансировки: `python make_plan.py out/v1_plans 1000 1`
2. Датасет (10 частей по 100 кадров, можно прервать и продолжить): `./run_v1.sh`
3. Тестовые серии: `CHECK_VIS=1 python gen.py out/v1_seq 1 301 --features all,stalls --stall-share 1 --pose-source mix --lighting 1 --series all --fps 5`
4. Упаковка и проверки: `python finalize_v1.py` -> datasets/noctalo22_v1/ (data.yaml, stats.md, checks.json)
5. Обучение и оценка: `python train_v1.py` -> runs/pose_v1/
