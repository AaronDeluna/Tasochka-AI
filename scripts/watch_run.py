"""Сторож обучения на сервере: копии весов и прогоны вопросов без участия человека.

Запускается рядом с обучением (во втором окне tmux) и раз в минуту смотрит на
номер шага в train_state.json:

  * с шага --from-step (2000) на каждом новом чекпойнте (каждые 1000 шагов) и на
    финальном шаге кладёт в exports/step_NNNNNN/ копию весов в bf16 (вдвое меньше,
    ~1 ГБ для 500M) + config.json + tokenizer.json + train_state.json. Эти папки
    забирает на Mac scripts/sync_checkpoint.sh.
  * каждые --eval-every шагов (5000) и на финальном шаге прогоняет 50 вопросов на
    английском и 50 на русском (tasochka/eval.py) и пишет ответы в
    exports/step_NNNNNN/eval_en.txt и eval_ru.txt.

Прогон идёт на процессоре (CUDA_VISIBLE_DEVICES=""), чтобы не отнять у обучения
ни памяти видеокарты, ни скорости: обучению процессор почти не нужен.

    python scripts/watch_run.py --run checkpoints/server-500m
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_step(run: Path) -> int:
    try:
        return int(json.loads((run / "train_state.json").read_text())["step"])
    except (OSError, ValueError, KeyError):
        return 0


def finished(log: Path) -> bool:
    try:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 4000))
            return b"saved final model" in f.read()
    except OSError:
        return False


def export(run: Path, step: int, out: Path) -> bool:
    """Копия весов шага в bf16. False, если во время копирования успел лечь новый чекпойнт."""
    import torch
    from safetensors.torch import load_file, save_file

    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    state = load_file(str(run / "weights.safetensors"))
    if read_step(run) != step:  # веса уже от следующего шага — попробуем позже
        shutil.rmtree(tmp)
        return False
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in state.items()},
              str(tmp / "weights.safetensors"))
    for name in ("config.json", "tokenizer.json", "train_state.json"):
        shutil.copy2(run / name, tmp / name)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return True


def run_eval(out: Path, threads: int) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(threads)}
    for lang in ("en", "ru"):
        dst = out / f"eval_{lang}.txt"
        tmp = out / f".eval_{lang}.tmp"
        with tmp.open("w", encoding="utf-8") as f:
            code = subprocess.call([sys.executable, "-m", "tasochka.eval", "--lang", lang,
                                    "--checkpoint", str(out)], cwd=ROOT, env=env,
                                   stdout=f, stderr=subprocess.STDOUT)
        tmp.rename(dst)
        print(f"{time.strftime('%H:%M')}   eval {lang}: {'ok' if code == 0 else f'ошибка {code}'} → {dst}",
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=ROOT / "checkpoints" / "server-500m")
    ap.add_argument("--log", type=Path, default=ROOT / "train.log")
    ap.add_argument("--from-step", type=int, default=2000)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args()

    exports = args.run / "exports"
    print(f"сторож: {args.run}, копии с шага {args.from_step} каждые {args.every}, "
          f"вопросы каждые {args.eval_every}", flush=True)
    while True:
        step = read_step(args.run)
        done = finished(args.log)
        due = step > 0 and step >= args.from_step and (step % args.every == 0 or done)
        out = exports / f"step_{step:06d}"
        if due and not out.exists():
            try:  # сторож не должен падать: ошибка — повтор через минуту
                if export(args.run, step, out):
                    print(f"{time.strftime('%H:%M')} шаг {step}: копия весов → {out}", flush=True)
                    if step % args.eval_every == 0 or done:
                        run_eval(out, args.threads)
            except Exception as e:  # noqa: BLE001
                print(f"{time.strftime('%H:%M')} шаг {step}: ошибка {e!r}, повторю", flush=True)
        if done and out.exists():
            print(f"{time.strftime('%H:%M')} обучение закончено, сторож выходит", flush=True)
            return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
