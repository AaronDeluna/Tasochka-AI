# Fine-tune Tasochka 500M on the server.  MODE=long: continue pretraining at 8k context (bigger RoPE theta).
# MODE=sft: train on dialogs, loss only on assistant replies.  Never touches the original checkpoint dir.
# usage: python ft500.py long|sft
import os, sys, json, math, time, random, shutil, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/workspace/tasochka')
from pathlib import Path
from safetensors.torch import save_file
from tasochka.model_torch import load_checkpoint
from tasochka.tokenizer import BPETokenizer
MODE = sys.argv[1]; R = Path('/workspace/ft'); dv = torch.device('cuda'); torch.manual_seed(0); random.seed(0)
SRC = Path('/workspace/tasochka/checkpoints/server-500m'); TR = 15592503049
ids = np.memmap(SRC / 'corpus_ids.bin', dtype=np.uint16, mode='r')
tok = BPETokenizer.load(SRC / 'tokenizer.json')
CFG = dict(long=dict(src=SRC, ctx=8192, theta=1e5, steps=400, seqs_per_step=32, lr=5e-5, warm=30, save_every=100),
           sft=dict(src=R / 'long' / 'final', ctx=8192, theta=None, steps=None, seqs_per_step=8, lr=2e-5, warm=20, save_every=100, epochs=2))[MODE]
OUT = R / MODE; OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / 'train.log', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
m, cfg = load_checkpoint(CFG['src'], dv); m.float()
cfg.context_length = CFG['ctx']
if CFG['theta']: cfg.rope_theta = CFG['theta']
m.cfg = cfg; m._rope_cache = None; m._rope_max_seq = 0
m.grad_checkpoint = os.environ.get('GC', '1') == '1'
CTX = CFG['ctx']
log(f'mode {MODE} from {CFG["src"]} ctx {CTX} theta {cfg.rope_theta} grad_ckpt {m.grad_checkpoint}')

def save(name):
    d = OUT / name; tmp = OUT / (name + '.tmp'); tmp.mkdir(exist_ok=True)
    save_file({k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in m.state_dict().items()}, str(tmp / 'weights.safetensors'))
    c = json.loads((SRC / 'config.json').read_text()); c['context_length'] = CTX; c['rope_theta'] = cfg.rope_theta
    (tmp / 'config.json').write_text(json.dumps(c, ensure_ascii=False, indent=2)); shutil.copy(SRC / 'tokenizer.json', tmp / 'tokenizer.json')
    if d.exists(): shutil.rmtree(d)
    tmp.rename(d); (OUT / 'LATEST').write_text(name); log('saved', d)

@torch.no_grad()
def val_long(n=12):
    """loss on held-out 8k windows: first 2k positions vs positions 6k-8k (long context should help the latter)"""
    m.eval(); st = np.random.RandomState(5).randint(TR, len(ids) - CTX - 1, n); a = b = 0.
    for s in st:
        x = torch.from_numpy(np.asarray(ids[s:s + CTX + 1], dtype=np.int64))[None].to(dv)
        with torch.autocast('cuda', dtype=torch.bfloat16): lo = m(x[:, :-1])
        l = F.cross_entropy(lo.float()[0], x[0, 1:], reduction='none'); a += l[:2048].mean().item(); b += l[-2048:].mean().item()
    m.train(); return a / n, b / n

# ---------------- data ----------------
if MODE == 'long':
    def batch(k):
        st = np.random.randint(0, TR - CTX - 1, k)
        x = torch.from_numpy(np.stack([np.asarray(ids[s:s + CTX + 1], dtype=np.int64) for s in st])).to(dv)
        return x[:, :-1], x[:, 1:], None
    steps = CFG['steps']
else:
    def enc(s): return list(tok.encode(s))
    dialogs = []
    for f in sorted((R / 'sft_data').glob('*.jsonl')):
        w = 2 if 'gpt' in f.name else 1
        for line in open(f, encoding='utf-8'):
            try: d = json.loads(line)['messages']
            except Exception: continue
            if not d or not all(isinstance(t.get('content'), str) and t.get('role') in ('system', 'user', 'assistant') for t in d): continue
            sysm = '\n'.join(t['content'].strip() for t in d if t['role'] == 'system'); d = [dict(t) for t in d if t['role'] != 'system']
            if not d or d[0]['role'] != 'user' or d[-1]['role'] != 'assistant': continue
            if sysm: d[0]['content'] = sysm + '\n\n' + d[0]['content'].strip()      # same as the site's chat template
            dialogs += [d] * w
    random.shuffle(dialogs); log('dialogs', len(dialogs))
    seqs, cur_x, cur_m = [], [], []
    for d in dialogs:
        xs, ms = [], []
        for t in d:
            if t['role'] == 'user': p = enc(f"<user>\n{t['content'].strip()}\n</user>\n<assistant>\n"); xs += p; ms += [0] * len(p)
            else:
                p = enc(f"{t['content'].strip()}\n</assistant>\n"); xs += p; ms += [1] * len(p)
        if len(xs) > CTX + 1 or not any(ms): continue
        if len(cur_x) + len(xs) > CTX + 1: seqs.append((cur_x, cur_m)); cur_x, cur_m = [], []
        cur_x += xs; cur_m += ms
    if cur_x: seqs.append((cur_x, cur_m))
    log('packed sequences', len(seqs), 'tokens', sum(len(s[0]) for s in seqs), 'trained tokens', sum(sum(s[1]) for s in seqs))
    nval = max(8, len(seqs) // 50); vseqs, tseqs = seqs[:nval], seqs[nval:]
    order = []
    for e in range(CFG['epochs']): o = list(range(len(tseqs))); random.shuffle(o); order += o
    steps = len(order) // CFG['seqs_per_step']; ptr = [0]
    def pad(s):
        x, mk = s; n = len(x); x = x + [0] * (CTX + 1 - n); mk = mk + [0] * (CTX + 1 - n)
        return torch.tensor(x[:-1]), torch.tensor(x[1:]), torch.tensor(mk[1:], dtype=torch.float32)
    def batch(k):
        b = [pad(tseqs[order[(ptr[0] + i) % len(order)]]) for i in range(k)]; ptr[0] += k
        return (torch.stack([t[0] for t in b]).to(dv), torch.stack([t[1] for t in b]).to(dv), torch.stack([t[2] for t in b]).to(dv))
    @torch.no_grad()
    def val_sft():
        m.eval(); a = n = 0.
        for s in vseqs:
            x, y, mk = [t[None].to(dv) for t in pad(s)]
            with torch.autocast('cuda', dtype=torch.bfloat16): lo = m(x)
            l = F.cross_entropy(lo.float()[0], y[0], reduction='none'); a += (l * mk[0]).sum().item(); n += mk.sum().item()
        m.train(); return a / max(n, 1)

decay = [p for p in m.parameters() if p.dim() >= 2]; nodecay = [p for p in m.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': nodecay, 'weight_decay': 0.0}], lr=CFG['lr'], betas=(0.9, 0.95), fused=True)
def lr_at(s):
    if s < CFG['warm']: return CFG['lr'] * (s + 1) / CFG['warm']
    p = (s - CFG['warm']) / max(1, steps - CFG['warm']); return CFG['lr'] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
MB = int(os.environ.get('MB', '1'))   # sequences per micro-batch
if MODE == 'long': a, b = val_long(); log(f'before: val loss first2k {a:.4f} last2k {b:.4f}')
else: log(f'before: sft val loss {val_sft():.4f}')
m.train(); t0 = time.time()
for s in range(steps):
    for g in opt.param_groups: g['lr'] = lr_at(s)
    tot = 0.
    for _ in range(CFG['seqs_per_step'] // MB):
        x, y, mk = batch(MB)
        with torch.autocast('cuda', dtype=torch.bfloat16): lo = m(x)
        l = F.cross_entropy(lo.float().reshape(-1, lo.shape[-1]), y.reshape(-1), reduction='none')
        l = l.mean() if mk is None else (l * mk.reshape(-1)).sum() / mk.sum().clamp(min=1)
        (l / (CFG['seqs_per_step'] // MB)).backward(); tot += l.item() / (CFG['seqs_per_step'] // MB)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if (s + 1) % 10 == 0:
        el = time.time() - t0; log(f'step {s+1}/{steps} loss {tot:.4f} lr {lr_at(s):.2e} {el/(s+1):.1f}s/step ETA {el/(s+1)*(steps-s-1)/60:.0f}min')
    if (s + 1) % CFG['save_every'] == 0 or s + 1 == steps:
        if MODE == 'long': a, b = val_long(); log(f'step {s+1}: val loss first2k {a:.4f} last2k {b:.4f}')
        else: log(f'step {s+1}: sft val loss {val_sft():.4f}')
        save(f'step_{s+1:04d}')
save('final'); log('DONE')
