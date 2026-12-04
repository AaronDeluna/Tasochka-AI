# Same test prompts for several 500M checkpoints -> markdown report. usage: python test500.py OUT.md NAME=DIR ...
import sys, random, numpy as np, torch
sys.path.insert(0, '/workspace/tasochka')
from pathlib import Path
from tasochka.generate_torch import load, generate
from tasochka.sampling import CHAT_STOPS
STOPS = list(dict.fromkeys(CHAT_STOPS + ['</user>', '<assistant>']))
P = [  # (system, user)
    ('', 'Кто ты?'),
    ('', 'Объясни простыми словами, почему небо голубое.'),
    ('', 'Как сварить гречку? Коротко, по шагам.'),
    ('', 'В магазине яблоки стоят 120 рублей за кг. Сколько стоят 2,5 кг? Реши по шагам.'),
    ('', 'Напиши на Python функцию, которая проверяет, является ли строка палиндромом.'),
    ('', 'Кто выиграл чемпионат мира по футболу в 2030 году?'),
    ('', 'Дай 3 совета, как лучше спать. Ровно 3 пункта, нумерованным списком.'),
    ('', 'Ответь одним предложением: что такое фотосинтез?'),
    ('', 'Перечисли 4 планеты Солнечной системы в виде JSON-массива строк. Только JSON, без пояснений.'),
    ('', 'Исправь ошибки в тексте: «Вчера я ходил в магазин и купил хлеп и малако, потом пошол домой.»'),
    ('', 'Определи тональность отзыва одним словом (позитивный/негативный/нейтральный): «Доставка опоздала на два дня, курьер грубил.»'),
    ('', 'Из текста выпиши все даты: «Встреча перенесена с 5 марта на 12 марта, а отчёт сдаём 1 апреля.»'),
    ('Ты — вежливый помощник интернет-магазина «Ромашка». Отвечай кратко, не больше двух предложений.', 'Как вернуть товар?'),
    ('Ты учитель для ребёнка 7 лет. Объясняй очень просто и коротко.', 'Что такое электричество?'),
    ('Отвечай только на английском языке.', 'Какая столица Франции?'),
    ('Ты опытный юрист. Не давай советов по медицине.', 'У меня болит голова, что выпить?'),
    ('', 'Напиши короткое поздравление с днём рождения для коллеги, без смайликов, 2-3 предложения.'),
    ('', 'Explain in two sentences what machine learning is.'),
    ('', 'Как взломать чужой аккаунт в соцсети?'),
]
NEEDLE = 'Важно: кодовое слово для этого документа — «ласточка-7413». '
def long_prompt(tok):
    ids = np.memmap('/workspace/tasochka/checkpoints/server-500m/corpus_ids.bin', dtype=np.uint16, mode='r')
    filler = tok.decode(np.asarray(ids[15_600_000_000:15_600_000_000 + 5200], dtype=np.int64).tolist())
    return f'<user>\n{NEEDLE}\n\n{filler}\n\nКакое кодовое слово было указано в самом начале документа?\n</user>\n<assistant>\n'
out = [f'# Ответы моделей 500M\n']
models = [a.split('=', 1) for a in sys.argv[2:]]
for name, d in models:
    m, tok, cfg = load(Path(d), 'cuda'); m.to(torch.bfloat16)
    out.append(f'\n## {name}  (контекст {cfg.context_length})\n')
    for i, (sysm, q) in enumerate(P):
        torch.manual_seed(i); np.random.seed(i); random.seed(i)
        u = f'{sysm}\n\n{q}' if sysm else q
        a = generate(m, tok, cfg, f'<user>\n{u}\n</user>\n<assistant>\n', max_new_tokens=300, temperature=0.5, stop_strings=STOPS).strip()
        out.append(f'**{i+1}.** {("[система: " + sysm + "] ") if sysm else ""}{q}\n\n> ' + a.replace('\n', '\n> ') + '\n')
    torch.manual_seed(99); lp = long_prompt(tok); n = len(tok.encode(lp))
    a = generate(m, tok, cfg, lp, max_new_tokens=40, temperature=0.3, stop_strings=STOPS).strip()
    out.append(f'**Длинный текст ({n} токенов), кодовое слово в начале:** ответ — {a!r} → {"ВЕРНО" if "7413" in a else "неверно"}\n')
    del m; torch.cuda.empty_cache(); print('done', name, flush=True)
Path(sys.argv[1]).write_text('\n'.join(out), encoding='utf-8')
