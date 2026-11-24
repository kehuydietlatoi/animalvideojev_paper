"""Step 30: LoRA B = LoRA on VideoJev-4B's language model + the hybrid head (jev_lin), trained end to end on AK.

What trains: LoRA adapters (rank --rank, alpha 2*rank) on the language model's attention + MLP linears
(full attention: q/k/v/o_proj; linear attention: in_proj_qkv, in_proj_z, out_proj; MLP: gate/up/down_proj) and the
hybrid head, initialised from the frozen-recipe head runs/head/c_ep80/head.pt (Jev cosine score + linear on decide).
Frozen: vision encoder (run live, no grad), base language-model weights.
Data: AK train manifest (21,587; unreadable clips from cache/train_o1/bad.json excluded). Every clip gets a fresh
random name order every epoch (seeded by clip id + epoch). Same fps rule / question / raw names as the caches.
Loss: BCE summed over the 140 classes, mean over clips (= train_head.py). Batch = --accum clips (one forward per clip,
VideoJev takes one video per call), AdamW, grad clip 1.0, 5% warm-up, cosine to 10% (= train_head.py schedule).
Val: --val_orders name orders (order k = the cache's order k, same seeding), every --eval_every optimizer steps and at
epoch end; best val per-class mAP checkpoint kept. Resumable (runs/lora/NAME/last.pt).

Usage:
  python train_lora.py --name B_r16 [--epochs 1] [--accum 16]             train
  python train_lora.py --name chk --check 20                             step-0 equivalence vs cache (no training)
  python train_lora.py --name B_r16 --eval test --orders 3               score a split with best.pt
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import av, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel, AutoProcessor
from peft import LoraConfig, inject_adapter_in_model
import metrics

HERE = Path(__file__).resolve().parent
VID = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition/video-002/video')
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--rank', type=int, default=16)
ap.add_argument('--lora_dropout', type=float, default=0.05)
ap.add_argument('--lr_lora', type=float, default=1e-4)
ap.add_argument('--lr_head', type=float, default=1e-4)
ap.add_argument('--wd', type=float, default=0.01)
ap.add_argument('--epochs', type=int, default=1)
ap.add_argument('--accum', type=int, default=16)
ap.add_argument('--eval_every', type=int, default=0, help='optimizer steps between val evals (0 = epoch end only)')
ap.add_argument('--val_orders', type=int, default=1)
ap.add_argument('--max_train', type=int, default=0)
ap.add_argument('--max_val', type=int, default=0)
ap.add_argument('--save_every', type=int, default=100, help='optimizer steps between resume checkpoints')
ap.add_argument('--head_init', default='runs/head/c_ep80/head.pt')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--check', type=int, default=0, help='step-0 equivalence on N val clips vs cache/val_o3, then exit')
ap.add_argument('--eval', default='', help='val|test: score this split with best.pt and exit')
ap.add_argument('--orders', type=int, default=3)
args = ap.parse_args()
torch.manual_seed(args.seed)
dev = 'cuda'
out = HERE / 'runs' / 'lora' / args.name; out.mkdir(parents=True, exist_ok=True)
acts = json.load(open(HERE / 'manifests/ak_official_actions.json'))
NAMES = [a['action'].strip().rstrip('.') + '.' for a in acts]
C, H, CTX = 140, 2560, 262144
QUESTION = 'Which action is the animal performing in this video?'

def rows_of(split):
    rows = [json.loads(l) for l in open(HERE / 'manifests/phase1' / f'{split}.jsonl')]
    bad = HERE / 'cache' / {'train': 'train_o1', 'val': 'val_o3', 'test': 'test_o3'}[split] / 'bad.json'
    bad = json.load(open(bad)) if bad.exists() else {}
    return [r for r in rows if r['clip_id'] not in bad]

def perm_for(clip_id, k):                      # identical to cache_feats.py (order k of the caches)
    seed = int(hashlib.sha256(f'{clip_id}/{k}'.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).permutation(C)

# ---------------------------------------------------------------- model
repo = str(HERE.parent / 'models/VideoJev-4B')
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
                                  attn_implementation='flash_attention_2')
model.prepare_for_inference()                  # eval + requires_grad False everywhere; head / vision in fp32
mod = sys.modules[type(model).__module__]
prepare_video = mod.prepare_video
lm = model.backbone.language_model
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj']
inject_adapter_in_model(LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=args.lora_dropout,
                                   target_modules=TARGETS, bias='none'), lm)
lora_params = [p for n, p in lm.named_parameters() if 'lora_' in n]
for p in lora_params:
    p.data = p.data.float(); p.requires_grad_(True)
lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))

class Capture(nn.Module):                      # what VideoJev's head reads: option_end states + decide state
    def __init__(self, head):
        super().__init__(); self.inner = head
    def forward(self, pairs, queries):
        self.pairs, self.queries = pairs, queries
        return self.inner(pairs.detach(), queries.detach())
model.head = Capture(model.head)

class Hybrid(nn.Module):                       # = train_head.py JevHead with --head jev_lin (fixed scale 10)
    def __init__(self):
        super().__init__()
        self.q, self.k, self.bias = nn.Linear(H, 512), nn.Linear(H, 512), nn.Parameter(torch.zeros(()))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)), requires_grad=False)
        self.lin = nn.Linear(H, C)
    def forward(self, O, D):                   # O [C, H] canonical order, D [H]
        k = F.normalize(self.k(O.float()), dim=-1, eps=1e-6)
        q = F.normalize(self.q(D.float()), dim=-1, eps=1e-6)
        return k @ q * self.log_scale.exp() + self.bias + self.lin(D.float())
head = Hybrid().to(dev)
sd = torch.load(HERE / args.head_init, map_location=dev)
missing = head.load_state_dict({k: v for k, v in sd.items() if k != 'seen'}, strict=True)

def score(pixels, record, clip_id, order_key, train):
    """One forward of the clip with one name order -> canonical [C] logits (grad iff train)."""
    with torch.inference_mode():
        feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
    feats = feats.clone()                      # leave inference mode (needed for autograd through the LM)
    perm = perm_for(clip_id, order_key) if isinstance(order_key, int) else \
        np.random.default_rng(int(hashlib.sha256(f'{clip_id}/{order_key}'.encode()).hexdigest()[:8], 16)).permutation(C)
    q = [{'id': clip_id, 'task': 'choice', 'query': QUESTION, 'options': [NAMES[j] for j in perm]}]
    (batch, _), = list(mod.prepare_query_groups(proc, record, q, CTX))
    with torch.set_grad_enabled(train):
        res = model(**batch, visual_features=feats)
        assert int(res.score_mask[0].sum()) == C
        P = model.head.pairs[0, :C]
        O = torch.empty_like(P); O[torch.as_tensor(perm, device=P.device)] = P     # shown order -> canonical
        s = head(O, model.head.queries[0])
    model.head.pairs = model.head.queries = None
    return s

class Clips(torch.utils.data.Dataset):         # decoding + resizing in worker processes
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]; path = str(VID / f"{r['clip_id']}.mp4")
        try:
            with av.open(path) as c:
                s = c.streams.video[0]
                dur = float(s.duration * s.time_base) if s.duration is not None else c.duration / 1e6
            pixels, record = prepare_video(proc, path, fps=8.0 if dur < 10 else 4.0, max_frames=2048, context=CTX)
            return i, pixels, record
        except Exception as e:
            return i, None, f'{type(e).__name__}: {e}'[:200]

def loader(rows):
    return torch.utils.data.DataLoader(Clips(rows), batch_size=None, shuffle=False, num_workers=args.workers,
                                       prefetch_factor=4, persistent_workers=False)

def evaluate(rows, orders):
    lm.eval(); head.eval()
    S = np.zeros((len(rows), C), np.float32); ok = np.zeros(len(rows), bool)
    with torch.no_grad():
        for i, pixels, record in loader(rows):
            if pixels is None:
                print('SKIP eval', rows[i]['clip_id'], record, flush=True); continue
            S[i] = np.mean([score(pixels, record, rows[i]['clip_id'], o, False).float().cpu().numpy() for o in range(orders)], 0)
            ok[i] = True
    lm.train(); head.train()
    return S, ok

def lora_state():
    return {n: p.detach().cpu() for n, p in lm.named_parameters() if 'lora_' in n}

def load_lora(sd):
    cur = dict(lm.named_parameters())
    for n, v in sd.items():
        cur[n].data.copy_(v.to(dev))

# ---------------------------------------------------------------- modes
if args.check:
    rows = rows_of('val')
    meta = json.load(open(HERE / 'cache/val_o3/meta.json'))
    pos = {c: i for i, c in enumerate(meta['clip_ids'])}
    O = np.load(HERE / 'cache/val_o3/options.npy', mmap_mode='r'); D = np.load(HERE / 'cache/val_o3/decide.npy', mmap_mode='r')
    rows = rows[:args.check]
    S, ok = evaluate(rows, 1)
    with torch.no_grad():
        Sc = np.stack([head(torch.from_numpy(np.array(O[pos[r['clip_id']], 0])).to(dev),
                            torch.from_numpy(np.array(D[pos[r['clip_id']], 0])).to(dev)).cpu().numpy() for r in rows])
    d = np.abs(S - Sc)
    top_agree = float((S.argmax(1) == Sc.argmax(1)).mean())
    res = dict(n=len(rows), max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()), top1_agree=top_agree,
               logit_range=[float(Sc.min()), float(Sc.max())])
    print('CHECK live(LoRA init) vs cached head:', res, flush=True)
    json.dump(res, open(out / 'check.json', 'w'), indent=1)
    sys.exit()

if args.eval:
    ck = torch.load(out / 'best.pt', map_location='cpu')
    load_lora(ck['lora']); head.load_state_dict(ck['head'])
    rows = rows_of(args.eval)
    t0 = time.time(); S, ok = evaluate(rows, args.orders)
    np.save(out / f'{args.eval}_scores_o{args.orders}.npy', S)
    Y = metrics.labels_matrix(rows)
    r = metrics.report(S[ok], Y[ok])
    json.dump(dict(split=args.eval, orders=args.orders, n=int(ok.sum()), ckpt_step=ck['step'], seconds=round(time.time() - t0),
                   report=r), open(out / f'{args.eval}_o{args.orders}.json', 'w'), indent=1)
    print(args.eval, args.orders, 'orders: mAP %.2f head %.2f mid %.2f tail %.2f' % tuple(100 * r[k] for k in ('mAP', 'mAP_head', 'mAP_middle', 'mAP_tail')))
    sys.exit()

# ---------------------------------------------------------------- training
train_rows = rows_of('train'); val_rows = rows_of('val')
if args.max_train:
    train_rows = train_rows[:args.max_train]
if args.max_val:
    val_rows = val_rows[:args.max_val]
Ytr = torch.from_numpy(metrics.labels_matrix(train_rows)).float()
Yva = metrics.labels_matrix(val_rows)
steps_per_epoch = math.ceil(len(train_rows) / args.accum)
total = steps_per_epoch * args.epochs
warm = max(1, int(0.05 * total))
opt = torch.optim.AdamW([dict(params=lora_params, lr=args.lr_lora), dict(params=list(head.parameters()), lr=args.lr_head)],
                        weight_decay=args.wd)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                          0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
state = dict(epoch=0, pos=0, step=0, best=-1.0, curve=[], skipped=[], seconds=0.0)
if (out / 'last.pt').exists():
    ck = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    load_lora(ck['lora']); head.load_state_dict(ck['head']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    state = ck['state']; print('resumed at', {k: state[k] for k in ('epoch', 'pos', 'step')}, flush=True)
json.dump(dict(args=vars(args), n_train=len(train_rows), n_val=len(val_rows), steps_per_epoch=steps_per_epoch,
               n_lora_params=sum(p.numel() for p in lora_params)), open(out / 'config.json', 'w'), indent=1)
print(f'train {len(train_rows)} clips, val {len(val_rows)}, {steps_per_epoch} steps/epoch x {args.epochs}, '
      f'LoRA params {sum(p.numel() for p in lora_params)/1e6:.1f}M', flush=True)

def save(path, extra=None):
    torch.save(dict(lora=lora_state(), head=head.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    state=state, step=state['step'], **(extra or {})), path)

def do_eval(tag):
    t = time.time(); S, ok = evaluate(val_rows, args.val_orders)
    r = metrics.report(S[ok], Yva[ok])
    rec = dict(tag=tag, step=state['step'], mAP=r['mAP'], mAP_head=r['mAP_head'], mAP_middle=r['mAP_middle'],
               mAP_tail=r['mAP_tail'], F1_top1=r['F1_top1'], eval_s=round(time.time() - t))
    state['curve'].append(rec); print('VAL', rec, flush=True)
    if r['mAP'] > state['best']:
        state['best'] = r['mAP']
        torch.save(dict(lora=lora_state(), head=head.state_dict(), step=state['step'], val=rec), out / 'best.pt')
        np.save(out / f'val_scores_o{args.val_orders}.npy', S)

if state['step'] == 0 and not state['curve']:
    do_eval('init')                            # LoRA B = 0 -> must equal the cached head (val, same orders)
lm.train(); head.train()
torch.cuda.reset_peak_memory_stats()
while state['epoch'] < args.epochs:
    ep = state['epoch']
    order = np.random.default_rng(args.seed * 1000 + ep).permutation(len(train_rows))
    rows_ep = [train_rows[j] for j in order[state['pos']:]]
    t0, n_done, tl, acc = time.time(), 0, 0.0, 0
    opt.zero_grad(set_to_none=True)
    for i, pixels, record in loader(rows_ep):
        r = rows_ep[i]
        if pixels is None:
            state['skipped'].append(r['clip_id']); print('SKIP', r['clip_id'], record, flush=True)
        else:
            try:
                s = score(pixels, record, r['clip_id'], f'train{ep}', True)
                yy = torch.from_numpy(metrics.labels_matrix([r])[0]).float().to(dev)
                loss = F.binary_cross_entropy_with_logits(s, yy, reduction='sum') / args.accum
                loss.backward(); tl += loss.item() * args.accum; acc += 1
            except torch.OutOfMemoryError:     # (added after launch; used only if the run restarts) skip + record
                s = loss = None; model.head.pairs = model.head.queries = None; torch.cuda.empty_cache()
                state['skipped'].append(r['clip_id'] + ':OOM'); print('SKIP OOM', r['clip_id'], record.get('tokens'), flush=True)
        n_done += 1
        if acc == args.accum or (i == len(rows_ep) - 1 and acc > 0):
            nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            state['step'] += 1; state['pos'] += n_done; state['seconds'] += time.time() - t0
            rate = state['seconds'] / max(1, state['pos'] + ep * len(train_rows))
            if state['step'] % 10 == 0:
                print(f"ep {ep} step {state['step']}/{total} pos {state['pos']}/{len(train_rows)} loss {tl/acc:.3f} "
                      f"{rate:.2f} s/clip  peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB  "
                      f"eta {rate*(total*args.accum - state['pos'] - ep*len(train_rows))/3600:.1f} h", flush=True)
            t0, n_done, tl, acc = time.time(), 0, 0.0, 0
            if state['step'] % args.save_every == 0:
                save(out / 'last.pt')
            if args.eval_every and state['step'] % args.eval_every == 0 and state['pos'] < len(train_rows):
                do_eval(f'ep{ep}_step{state["step"]}'); save(out / 'last.pt')
    state['epoch'] += 1; state['pos'] = 0
    do_eval(f'ep{ep}_end'); save(out / 'last.pt')
json.dump(dict(args=vars(args), best_val=state['best'], curve=state['curve'], skipped=state['skipped'],
               train_seconds=round(state['seconds'])), open(out / 'metrics.json', 'w'), indent=1)
print('done; best val mAP', state['best'], flush=True)
