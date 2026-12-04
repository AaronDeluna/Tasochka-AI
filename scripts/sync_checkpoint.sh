#!/usr/bin/env bash
# Забирает чекпойнты Тасочки 500M с сервера на Mac по кругу, пока идёт обучение.
#
#   scripts/sync_checkpoint.sh root@HOST PORT               # обычный запуск
#   scripts/sync_checkpoint.sh root@HOST PORT --streams 12  # больше потоков
#   scripts/sync_checkpoint.sh root@HOST PORT --once        # один проход
#
# Куда: ~/tasochka-checkpoints/tasochka-500m/ (не Desktop: его macOS выгружает в iCloud)
#   step_002000/, step_003000/, …  веса в bf16 (~1 ГБ), config, tokenizer — готовая модель
#                                  для generate; на шагах 5000, 10000, … и на финальном
#                                  ещё eval_en.txt и eval_ru.txt
#   latest/                        полная копия с оптимизатором (~6 ГБ) раз в 3000 шагов
#                                  и на финальном шаге: из неё можно продолжить обучение.
#                                  Целая, только если внутри есть .full_ok.json
#
# Модели качаются первыми. Как всё устроено — в scripts/sync_checkpoint.py.
#
# Mac не уснёт, пока скрипт работает (caffeinate), но крышку не закрывай и держи
# его на зарядке. Остановить: Ctrl+C, при новом запуске продолжит с того же места.
set -euo pipefail
exec caffeinate -ims /usr/bin/python3 -u "$(dirname "$0")/sync_checkpoint.py" "$@"
