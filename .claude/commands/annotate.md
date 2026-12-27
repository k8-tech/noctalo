---
description: Разметчик лошадей: открыть, разобрать правки, дообучить модель, подготовить новую партию
---
Все пути от `noctalo-synth-prototype-v0.3/`, python: `.venv/bin/python`. Отвечай по-русски и коротко.

1. Подними разметчик: `preview_start` с name "annotator" (.claude/launch.json, http://localhost:5199) и покажи панель браузера.
2. Посмотри `real/anno26/*/checked/`. Партия согласована, когда у всех её кадров `done: true`.
3. Есть новая согласованная партия:
   - `tools/annotator/compare.py <batch>`: повторяющиеся ошибки запиши в `real/anno26/RULES.md`;
   - проверь, что ноутбук на зарядке (`pmset -g batt`), и дообучи модель в фоне: `caffeinate -i .venv/bin/python tools/annotator/model/train.py`;
   - сообщи счёт на отложенных кадрах до и после (`runs/anno26/history.jsonl`); если стало хуже, старая модель остаётся;
   - сделай следующую партию: `tools/annotator/model/predict.py <N>`; N растёт: 10, 20, 40, не больше 60.
4. Черновики новой партии просмотри сам по картинкам и по RULES.md, явные ошибки исправь в `draft/` до того, как звать проверять.
5. Модели ещё нет (`runs/anno26/current.pt`): первое обучение `train.py --base` (долгое, только на зарядке, спроси перед запуском).

Аргументы пользователя: $ARGUMENTS
