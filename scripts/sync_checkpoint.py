"""Скачивание чекпойнтов 500M с сервера на Mac в несколько потоков.

Запускать через scripts/sync_checkpoint.sh (он не даёт Mac уснуть). Что делает:

  1. Сначала модели step_NNNNNN (bf16, ~1 ГБ), начиная с самой новой, и ответы
     eval_*.txt к ним.
  2. Потом полную копию для продолжения обучения (~6 ГБ). Чтобы файлы не менялись
     во время скачивания, на сервере сначала делается снимок full/step_NNNNNN из
     жёстких ссылок: обучение не переписывает чекпойнт, а подменяет его новым
     файлом, поэтому снимок остаётся прежним. Снимки на сервере не удаляются.
  3. Если за время полной копии появилась новая модель, полная копия ставится на
     паузу и потом продолжается с того же места.

Файлы качаются кусками по нескольким отдельным SSH-соединениям: на дальней связи
с потерями одно соединение не может разогнаться. Готовые куски записываются в
.dl/, после обрыва заново качаются только недостающие. Папка появляется под своим
именем, только когда скачана целиком; latest/ заменяется так же.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

CHUNK = 8 << 20
MIN_FREE = 8 << 30
MODEL_FILES = ("weights.safetensors", "config.json", "tokenizer.json", "train_state.json")
FULL_FILES = ("weights.safetensors", "config.json", "optimizer.pt", "tokenizer.json",
              "train_state.json")
EVAL_FILES = ("eval_en.txt", "eval_ru.txt")
MARK = ".full_ok.json"  # есть только у целой полной копии

# Выполняется на сервере: читает команды (строки JSON) и отвечает строкой JSON,
# а для get — ещё и байтами файла.
SERVER = r'''
import json, os, sys, time
RUN, LOG = sys.argv[1], sys.argv[2]
FULL = ("weights.safetensors", "config.json", "optimizer.pt", "tokenizer.json", "train_state.json")
out = sys.stdout.buffer

def info(d):
    r = {}
    for n in os.listdir(d):
        if not n.startswith("."):
            s = os.stat(os.path.join(d, n))
            r[n] = [s.st_size, s.st_mtime_ns, s.st_ino]
    return r

def step_of(d):
    try:
        with open(os.path.join(d, "train_state.json")) as f:
            return int(json.load(f)["step"])
    except (OSError, ValueError, KeyError):
        return 0

def listing():
    exports, base = {}, os.path.join(RUN, "exports")
    for n in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        if n.startswith("step_") and n[5:].isdigit():
            exports[n] = info(os.path.join(base, n))
    fin = False
    if os.path.exists(LOG):
        with open(LOG, "rb") as f:
            f.seek(max(0, os.path.getsize(LOG) - 4000))
            fin = b"saved final model" in f.read()
    return {"exports": exports, "fin": fin, "step": step_of(RUN)}

def snap():
    base = os.path.join(RUN, "full")
    os.makedirs(base, exist_ok=True)
    for _ in range(12):
        step = step_of(RUN)
        name = "step_%06d" % step
        dst = os.path.join(base, name)
        if step and os.path.isdir(dst):
            return {"name": name, "files": info(dst)}
        tmp = os.path.join(base, ".tmp_%d_%d" % (os.getpid(), time.time_ns()))
        os.mkdir(tmp)
        try:
            for n in FULL:
                os.link(os.path.join(RUN, n), os.path.join(tmp, n))
            m = {n: os.stat(os.path.join(tmp, n)).st_mtime for n in FULL}
            last = m["train_state.json"]
            # train_state.json пишется последним: если какой-то файл новее него или
            # веса намного старше, ссылки попали на середину сохранения.
            if step and step_of(tmp) == step and max(m.values()) <= last \
                    and last - min(m["weights.safetensors"], m["optimizer.pt"]) < 120:
                os.rename(tmp, dst)
                return {"name": name, "files": info(dst)}
        except FileNotFoundError:
            pass
        for n in os.listdir(tmp):
            os.unlink(os.path.join(tmp, n))  # только ссылки этого снимка
        os.rmdir(tmp)
        time.sleep(5)
    return {"error": "no consistent checkpoint yet"}

def reply(obj):
    out.write((json.dumps(obj) + "\n").encode())

reply({"ready": 1})
out.flush()
for line in sys.stdin:
    q = json.loads(line)
    try:
        if q["op"] == "list":
            reply(listing())
        elif q["op"] == "snap":
            reply(snap())
        else:
            with open(os.path.join(RUN, q["path"]), "rb") as f:
                s = os.fstat(f.fileno())
                if [s.st_size, s.st_mtime_ns, s.st_ino] != q["id"]:
                    raise OSError("file changed on server")
                f.seek(q["off"])
                data = f.read(q["len"])
            if len(data) != q["len"]:
                raise OSError("short read")
            reply({"ok": 1})
            out.write(data)
    except Exception as e:
        reply({"error": repr(e)})
    out.flush()
'''


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M')} {text}", flush=True)


class RemoteError(RuntimeError):
    """Сервер ответил ошибкой (связь при этом в порядке)."""


class NoSpace(RuntimeError):
    """На диске Mac останется меньше 8 ГБ."""


class Remote:
    """Одно SSH-соединение с программой SERVER на другом конце."""

    def __init__(self, cfg: argparse.Namespace):
        code = base64.b64encode(SERVER.encode()).decode()
        cmd = (f"python3 -u -c \"import base64;exec(base64.b64decode('{code}'))\" "
               f"'{cfg.remote}' '{cfg.remote_log}'")
        # stderr прячем: туда сервер печатает приветствие при каждом входе.
        self.p = subprocess.Popen(ssh_argv(cfg) + [cmd], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            if not self._line().get("ready"):
                raise ConnectionError("неожиданный ответ сервера")
        except BaseException:
            self.close()
            raise

    def _line(self) -> dict:
        line = self.p.stdout.readline()
        if not line.endswith(b"\n"):
            raise ConnectionError("соединение закрыто")
        try:
            return json.loads(line)
        except ValueError as e:
            raise ConnectionError("неожиданный ответ сервера") from e

    def ask(self, **q) -> dict:
        self.p.stdin.write((json.dumps(q) + "\n").encode())
        self.p.stdin.flush()
        r = self._line()
        if "error" in r:
            raise RemoteError(r["error"])
        return r

    def get(self, path: str, ident: list, off: int, length: int) -> bytes:
        self.ask(op="get", path=path, id=ident, off=off, len=length)
        data = self.p.stdout.read(length)
        if len(data) != length:
            raise ConnectionError("соединение оборвалось")
        return data

    def close(self) -> None:
        self.p.kill()
        self.p.wait()
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass


def ssh_argv(cfg: argparse.Namespace) -> list:
    # ControlPath=none: каждому потоку нужно своё соединение, а не общее.
    return ["ssh", "-p", str(cfg.port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
            "-o", "ControlMaster=no", "-o", "ControlPath=none", cfg.host]


def remote_ask(cfg: argparse.Namespace, op: str) -> dict:
    r = Remote(cfg)
    try:
        return r.ask(op=op)
    finally:
        r.close()


class Part:
    """Недокачанный файл и список его готовых кусков (<имя>.parts)."""

    def __init__(self, folder: Path, name: str, remote_path: str, ident: list):
        self.path, self.remote_path, self.ident = folder / name, remote_path, ident
        self.log = folder / (name + ".parts")
        self.size = ident[0]
        self.lock = threading.Lock()
        head = json.dumps([ident, CHUNK])
        self.done = set()
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        if lines and lines[0] == head and self.path.exists() \
                and self.path.stat().st_size == self.size:
            self.done = {int(x) for x in lines[1:] if x.isdigit()}
        else:  # файла ещё нет, или на сервере уже другой
            with self.path.open("wb") as f:
                f.truncate(self.size)
            self.log.write_text(head + "\n")

    def missing(self) -> list:
        n = (self.size + CHUNK - 1) // CHUNK
        return [i for i in range(n) if i not in self.done]

    def length(self, i: int) -> int:
        return min(CHUNK, self.size - i * CHUNK)

    def write(self, i: int, data: bytes) -> None:
        with self.lock:
            with self.path.open("r+b") as f:
                f.seek(i * CHUNK)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            with self.log.open("a") as f:  # отмечаем, только когда кусок уже на диске
                f.write(f"{i}\n")
            self.done.add(i)


def fetch(cfg: argparse.Namespace, title: str, remote_dir: str, files: dict,
          folder: Path, preempt=None) -> bool:
    """Скачать files {имя: [размер, время, inode]} в folder.

    True — всё скачано; False — пауза: preempt() вернул True. При обрыве связи
    бросает ConnectionError, готовые куски остаются на диске.
    """
    folder.mkdir(parents=True, exist_ok=True)
    parts = [Part(folder, n, f"{remote_dir}/{n}", i) for n, i in files.items()]
    todo: queue.Queue = queue.Queue()
    left = 0
    for p in parts:
        for i in p.missing():
            todo.put((p, i))
            left += p.length(i)
    if left + MIN_FREE > shutil.disk_usage(cfg.local).free:
        raise NoSpace(f"{title}: мало места на диске (должно остаться 8 ГБ), не качаю")

    stop = threading.Event()
    lock = threading.Lock()
    got = [0]
    errors: list = []

    def worker(n: int) -> None:
        conn, fails = None, 0
        stop.wait(n * 0.5)  # не открывать все соединения разом: сервер может отказать
        try:
            while not stop.is_set():
                try:
                    p, i = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    if conn is None:
                        conn = Remote(cfg)
                    data = conn.get(p.remote_path, p.ident, i * CHUNK, p.length(i))
                except (OSError, ValueError) as e:  # обрыв связи: переподключиться
                    todo.put((p, i))
                    if conn is not None:
                        conn.close()
                        conn = None
                    fails += 1
                    if fails >= 5:
                        errors.append(e)
                        return
                    stop.wait(5 * fails)
                    continue
                p.write(i, data)
                fails = 0
                with lock:
                    got[0] += len(data)
        except Exception as e:  # noqa: BLE001 — ошибка сервера или диска: остановить всех
            errors.append(e)
            stop.set()
        finally:
            if conn is not None:
                conn.close()

    threads = [threading.Thread(target=worker, args=(n,), daemon=True)
               for n in range(min(cfg.streams, todo.qsize()))]
    started = last_print = last_check = time.time()
    last_got = 0
    if left > 50 << 20:
        say(f"{title}: качаю {left / 1e9:.1f} ГБ в {len(threads)} потоков")
    for t in threads:
        t.start()
    paused = False
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
            now = time.time()
            if now - last_print >= cfg.report:
                speed = (got[0] - last_got) / (now - last_print)
                eta = f", ещё ~{(left - got[0]) / speed / 60:.0f} мин" if speed > 0 else ""
                say(f"{title}: {got[0] / 1e9:.2f} из {left / 1e9:.2f} ГБ, "
                    f"{speed / 1e6:.1f} МБ/с{eta}")
                last_print, last_got = now, got[0]
            if preempt and not paused and now - last_check >= cfg.check:
                last_check = now
                if preempt():
                    paused = True
                    stop.set()  # потоки докачают свой кусок и остановятся
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=60)

    if any(p.missing() for p in parts):
        fatal = [e for e in errors if not isinstance(e, (ConnectionError, BrokenPipeError))]
        if fatal:
            raise fatal[0]
        if paused:
            return False
        raise ConnectionError(str(errors[0]) if errors else "скачано не всё")
    for p in parts:
        p.log.unlink()
    if left > 50 << 20:
        sec = max(time.time() - started, 0.1)
        say(f"{title}: скачано {left / 1e9:.1f} ГБ за {sec / 60:.0f} мин, "
            f"{left / sec / 1e6:.1f} МБ/с")
    return True


def pick(files: dict, names: tuple) -> dict:
    return {n: files[n] for n in names if n in files}


def missing_models(cfg: argparse.Namespace, st: dict) -> list:
    """Модели, которых ещё нет на Mac, новые первыми."""
    names = sorted(st["exports"], reverse=True)
    last = names[0] if names else None
    return [n for n in names if not (cfg.local / n).exists()
            and len(pick(st["exports"][n], MODEL_FILES)) == len(MODEL_FILES)
            and (int(n[5:]) % cfg.every == 0 or (st["fin"] and n == last))]


def local_full_step(cfg: argparse.Namespace) -> int:
    try:
        return int(json.loads((cfg.local / "latest" / MARK).read_text())["step"])
    except (OSError, ValueError, KeyError):
        return 0  # копии нет, или она осталась от старого скрипта


def install_full(cfg: argparse.Namespace, done: Path, step: int) -> None:
    (done / MARK).write_text(json.dumps({"step": step}))
    latest, old = cfg.local / "latest", cfg.local / "latest.old"
    if latest.exists():
        shutil.rmtree(old, ignore_errors=True)
        latest.rename(old)
    done.rename(latest)
    shutil.rmtree(old, ignore_errors=True)


def sync_models(cfg: argparse.Namespace, st: dict) -> None:
    for name in missing_models(cfg, st):
        tmp = cfg.local / ".dl" / name
        if fetch(cfg, f"шаг {int(name[5:])}", f"exports/{name}",
                 pick(st["exports"][name], MODEL_FILES), tmp):
            tmp.rename(cfg.local / name)
            say(f"шаг {int(name[5:])} скачан → {cfg.local / name}")


def sync_evals(cfg: argparse.Namespace, st: dict) -> None:
    for name, files in st["exports"].items():
        if not (cfg.local / name).is_dir():
            continue
        for ev, ident in pick(files, EVAL_FILES).items():
            dst = cfg.local / name / ev
            if dst.exists() and dst.stat().st_size == ident[0]:
                continue
            tmp = cfg.local / ".dl" / f"{name}_eval"
            if fetch(cfg, ev, f"exports/{name}", {ev: ident}, tmp):
                os.replace(tmp / ev, dst)
                say(f"шаг {int(name[5:])}: ответы {ev} скачаны")


def sync_full(cfg: argparse.Namespace, st: dict) -> bool:
    """Полная копия. False — поставлена на паузу ради новой модели."""
    have, plan = local_full_step(cfg), cfg.local / ".dl" / "full.json"
    job = json.loads(plan.read_text()) if plan.exists() else None
    if job and (int(job["name"][5:]) <= have
                or (st["fin"] and int(job["name"][5:]) != st["step"])):
        # Уже скачана или устарела: нужна финальная. Удаляем только свою недокачку.
        shutil.rmtree(cfg.local / ".dl" / f"full_{job['name']}", ignore_errors=True)
        plan.unlink()
        job = None
    if job is None:
        due = st["step"] and (not have or st["step"] - have >= cfg.full_every
                              or (st["fin"] and st["step"] != have))
        if not due:
            return True
        try:
            job = remote_ask(cfg, "snap")
        except RemoteError as e:
            say(f"полная копия: снимок на сервере пока не получился ({e})")
            return True
        plan.parent.mkdir(parents=True, exist_ok=True)
        tmp_plan = plan.with_suffix(".tmp")
        tmp_plan.write_text(json.dumps(job))
        os.replace(tmp_plan, plan)

    step = int(job["name"][5:])
    folder = cfg.local / ".dl" / f"full_{job['name']}"

    def newer_model() -> bool:
        try:
            now = remote_ask(cfg, "list")
        except (OSError, RemoteError):
            return False
        return bool(missing_models(cfg, now)) or (now["fin"] and not st["fin"])

    try:
        done = fetch(cfg, f"полная копия шага {step}", f"full/{job['name']}",
                     pick(job["files"], FULL_FILES), folder, preempt=newer_model)
    except RemoteError:
        plan.unlink()  # снимок на сервере пропал или изменился: в следующий раз взять новый
        raise
    if done:
        got = json.loads((folder / "train_state.json").read_text())["step"]
        if got != step:
            raise RuntimeError(f"в полной копии шаг {got}, а должен быть {step}")
        install_full(cfg, folder, step)
        plan.unlink()
        say(f"полная копия шага {step} готова → {cfg.local / 'latest'}")
    return done


def finished(cfg: argparse.Namespace, st: dict) -> bool:
    last = cfg.local / f"step_{st['step']:06d}"
    return bool(st["fin"] and st["step"] and local_full_step(cfg) == st["step"]
                and (last / "weights.safetensors").exists()
                and all((last / e).exists() and (last / e).stat().st_size for e in EVAL_FILES))


def sync_once(cfg: argparse.Namespace) -> bool:
    """Один проход. True — обучение закончено и всё скачано."""
    while True:
        st = remote_ask(cfg, "list")
        sync_models(cfg, st)
        sync_evals(cfg, st)
        if sync_full(cfg, st):
            break
        say("появилась новая модель: сначала скачаю её, потом продолжу полную копию")
    st = remote_ask(cfg, "list")
    free = shutil.disk_usage(cfg.local).free / 1e9
    say(f"проверено, шаг на сервере: {st['step']}, полная копия на Mac: "
        f"{local_full_step(cfg) or 'ещё нет'}, свободно {free:.0f} ГБ")
    return finished(cfg, st)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("port", type=int)
    ap.add_argument("--every", type=int, default=1000, help="шаг между моделями")
    ap.add_argument("--full-every", type=int, default=3000, help="шаг между полными копиями")
    ap.add_argument("--streams", type=int, default=8, help="сколько соединений одновременно")
    ap.add_argument("--interval", type=int, default=600, help="пауза между проходами, секунд")
    ap.add_argument("--report", type=int, default=300, help="как часто писать скорость, секунд")
    ap.add_argument("--check", type=int, default=180,
                    help="как часто искать новую модель во время полной копии, секунд")
    ap.add_argument("--once", action="store_true", help="один проход и выход")
    cfg = ap.parse_args()
    env = os.environ.get
    cfg.remote = env("REMOTE_RUN", "/workspace/tasochka/checkpoints/server-500m")
    cfg.remote_log = env("REMOTE_LOG", "/workspace/tasochka/train.log")
    cfg.local = Path(env("LOCAL_DIR", str(Path.home() / "tasochka-checkpoints/tasochka-500m")))
    cfg.local.mkdir(parents=True, exist_ok=True)
    latest, old = cfg.local / "latest", cfg.local / "latest.old"
    if old.exists() and not latest.exists():  # прервались посреди замены
        old.rename(latest)

    print(f"забираю {cfg.host} → {cfg.local}, проход каждые {cfg.interval // 60} мин, "
          f"потоков: {cfg.streams}, полная копия раз в {cfg.full_every} шагов (Ctrl+C — стоп)",
          flush=True)
    while True:
        try:
            if sync_once(cfg):
                say(f"обучение закончено, всё скачано в {cfg.local}")
                return
        except NoSpace as e:
            say(str(e))
        except (OSError, RemoteError) as e:
            say(f"не получилось ({e}), повторю позже, скачанные куски сохранены")
        except Exception as e:  # noqa: BLE001 — скачивание не должно падать за ночь
            say(f"ошибка {e!r}, повторю позже")
        if cfg.once:
            return
        time.sleep(cfg.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nостановлено, при следующем запуске продолжу с того же места", flush=True)
