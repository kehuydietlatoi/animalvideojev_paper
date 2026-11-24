"""Step 5: head-only training on cached frozen VideoJev-4B states (PLAN.md, version A + fixed-head baseline).

--head jev    : VideoJev CosineDecisionHead (q, k: 2560->512, L2-norm, logit = 10*cos + shared scalar bias),
                initialized from VideoJev-4B (--init random for the ablation). Open-vocab: scores any name.
--head jev_res: (a) Jev head + per-class residual r_c (512-d, zero init) added to each class key before L2-norm.
                Seen classes get r_c; unseen classes keep r_c = 0 -> still scored from their name only.
--head jev_lin: (b) hybrid: Jev score + linear score on the <|decide|> state (zero init); the linear part is
                applied to seen classes only, unseen classes get the Jev score alone.
--head linear : fixed 140-way classifier on the <|decide|> state (Linear 2560->140, zero init). Same features, same
                loss/schedule; cannot score unseen names (baseline for the open-vocab claim).
--loss bce | asl (Asymmetric Loss, Ridnik et al. 2021: gamma_neg 4, gamma_pos 0, clip 0.05).
Schedule (VideoJev stage 1): AdamW lr 3e-4, wd 0.01, grad clip 1.0, 5% warm-up, cosine to 10%.
Model selection: best val mAP over epochs (val = 3 cached name orders, scores averaged).
Train cache: one random name order per clip. Only clips marked done are used (so it runs on a partial cache).

Usage: python train_head.py --name A_bce [--head jev|linear] [--loss bce|asl] [--init vj|random] [--epochs 10]
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
import metrics

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--head', default='jev', choices=['jev', 'linear', 'jev_res', 'jev_lin'])
ap.add_argument('--loss', default='bce', choices=['bce', 'asl'])
ap.add_argument('--init', default='vj', choices=['vj', 'random'])
ap.add_argument('--epochs', type=int, default=10)
ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--train', default='cache/train_o1')
ap.add_argument('--val', default='cache/val_o3')
ap.add_argument('--max_train', type=int, default=0, help='debug: cap #train clips')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--proj_dim', type=int, default=512, help='q/k projection width (VideoJev: 512; !=512 forces random init)')
ap.add_argument('--no_norm', action='store_true', help='dot product instead of cosine (score = q.k/sqrt(dim) + b)')
ap.add_argument('--learn_scale', action='store_true', help='learnable logit scale instead of the fixed 10')
ap.add_argument('--wd', type=float, default=0.01, help='AdamW weight decay')
ap.add_argument('--dropout', type=float, default=0.0, help='dropout on the decide state before the per-class linear part (train only)')
ap.add_argument('--unseen_seed', type=int, default=-1, help='strict unseen protocol: classes held out in manifests/phase1/unseen_seed{N}.json get no per-class params; epoch selection on SEEN val mAP only')
ap.add_argument('--tv_split', default='', help='step 28: JSON with a "val" clip-id list; pool = train_o1 + val_o3 (order 0); val = listed clips (1 order), train = rest')
ap.add_argument('--debug_holdout', type=int, default=0, help='debug only: use the last K cached TRAIN clips as val')
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = 'cuda'
out = HERE / 'runs' / 'head' / args.name; out.mkdir(parents=True, exist_ok=True)

def load(d, cap=0):
    d = HERE / d
    meta = json.load(open(d / 'meta.json'))
    ids = np.flatnonzero(np.load(d / 'done.npy'))
    if cap:
        ids = ids[:cap]
    man = {json.loads(l)['clip_id']: json.loads(l) for l in open(meta['manifest'])}
    Y = metrics.labels_matrix([man[meta['clip_ids'][i]] for i in ids])
    O = torch.from_numpy(np.load(d / 'options.npy', mmap_mode='r')[ids]).to(dev)   # [N, n_orders, C, H] fp16
    D = torch.from_numpy(np.load(d / 'decide.npy', mmap_mode='r')[ids]).to(dev)    # [N, n_orders, H]
    cls = meta.get('class_ids', list(range(Y.shape[1])))                             # classes shown in the prompt
    Y = Y[:, cls]
    return O, D, torch.from_numpy(Y).float().to(dev), Y, torch.tensor(cls, device=dev)

def load_pool(val_ids):
    parts = {'tr': [], 'va': []}
    for d, orders in (('cache/train_o1', [0]), ('cache/val_o3', [0])):
        d = HERE / d
        meta = json.load(open(d / 'meta.json'))
        bad = json.load(open(d / 'bad.json')) if (d / 'bad.json').exists() else {}
        done = np.load(d / 'done.npy')
        man = {json.loads(l)['clip_id']: json.loads(l) for l in open(meta['manifest'])}
        for key, want in (('tr', False), ('va', True)):
            ids = [i for i, c in enumerate(meta['clip_ids']) if done[i] and c not in bad and (c in val_ids) == want]
            O = np.load(d / 'options.npy', mmap_mode='r')[ids][:, orders]
            D = np.load(d / 'decide.npy', mmap_mode='r')[ids][:, orders]
            parts[key].append((O, D, metrics.labels_matrix([man[meta['clip_ids'][i]] for i in ids])))
    res = []
    for key in ('tr', 'va'):
        O = torch.from_numpy(np.concatenate([p[0] for p in parts[key]])).to(dev)
        D = torch.from_numpy(np.concatenate([p[1] for p in parts[key]])).to(dev)
        Y = np.concatenate([p[2] for p in parts[key]])
        res.append((O, D, Y))
    return res

t0 = time.time()
if args.tv_split:
    val_ids = set(json.load(open(HERE / args.tv_split))['val'])
    (Otr, Dtr, Ytr_np), (Ova, Dva, Yva) = load_pool(val_ids)
    Ytr = torch.from_numpy(Ytr_np).float().to(dev)
    cls_tr = cls_va = torch.arange(140, device=dev)
    assert len(Ova) == len(val_ids), (len(Ova), len(val_ids))
else:
    Otr, Dtr, Ytr, Ytr_np, cls_tr = load(args.train, args.max_train)
if args.tv_split:
    pass
elif args.debug_holdout:                        # smoke test while the val cache is not built yet
    K = args.debug_holdout
    Ova, Dva, Yva, cls_va = Otr[-K:], Dtr[-K:], Ytr_np[-K:], cls_tr
    Otr, Dtr, Ytr = Otr[:-K], Dtr[:-K], Ytr[:-K]
else:
    Ova, Dva, _, Yva, cls_va = load(args.val)
C, H = 140, Otr.shape[3]                      # per-class params always sized for all 140 AK classes
unseen = None
if args.unseen_seed >= 0:
    us = json.load(open(HERE / 'manifests/phase1' / f'unseen_seed{args.unseen_seed}.json'))
    unseen = us['unseen_ids']
    assert cls_tr.tolist() == us['seen_ids'], 'train cache must list exactly the seen classes (strict protocol)'
    assert not (Ytr_np.sum(0) == 0).all()
assert len(cls_va) == C, 'val cache must contain all 140 names (generalized protocol)'
print(f'train {len(Otr)} clips, val {len(Ova)} clips x {Ova.shape[1]} orders; loaded in {time.time()-t0:.0f}s', flush=True)

class JevHead(nn.Module):
    def __init__(self):
        super().__init__()
        P = args.proj_dim
        self.q, self.k, self.bias = nn.Linear(H, P), nn.Linear(H, P), nn.Parameter(torch.zeros(()))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)), requires_grad=args.learn_scale)
        self.res = nn.Parameter(torch.zeros(C, P)) if args.head == 'jev_res' else None
        self.lin = nn.Linear(H, C) if args.head == 'jev_lin' else None
        if self.lin is not None:
            nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)
        self.register_buffer('seen', torch.ones(C))   # 1 = class has per-class parameters (unseen runs: 0)
        if unseen is not None:
            self.seen[unseen] = 0
        if args.init == 'vj' and P == 512:
            repo = HERE.parent / 'models/VideoJev-4B'
            idx = json.load(open(repo / 'model.safetensors.index.json'))['weight_map']
            sd = {}
            for k in ('q.weight', 'q.bias', 'k.weight', 'k.bias', 'bias'):
                with safe_open(repo / idx['head.' + k], 'pt') as f:
                    sd[k] = f.get_tensor('head.' + k).float()
            self.load_state_dict(sd, strict=False)
    def forward(self, O, D, cls):                  # O [B, c, H] for class ids cls [c], D [B, H]
        k = self.k(O.float())
        if self.res is not None:
            k = k + self.res[cls] * self.seen[cls][:, None]
        q = self.q(D.float())
        if args.no_norm:                           # raw dot product: keeps vector length ("strength")
            s = torch.einsum('bcd,bd->bc', k, q) / math.sqrt(k.shape[-1]) + self.bias
        else:                                      # VideoJev: cosine x scale (fixed 10 unless --learn_scale)
            k, q = F.normalize(k, dim=-1, eps=1e-6), F.normalize(q, dim=-1, eps=1e-6)
            s = torch.einsum('bcd,bd->bc', k, q) * self.log_scale.exp() + self.bias
        if self.lin is not None:
            s = s + self.lin(F.dropout(D.float(), args.dropout, self.training))[:, cls] * self.seen[cls]
        return s

class LinearHead(nn.Module):
    def __init__(self):
        super().__init__(); self.fc = nn.Linear(H, C)
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias)
    def forward(self, O, D, cls):
        return self.fc(F.dropout(D.float(), args.dropout, self.training))[:, cls]

def asl(logits, y, gn=4.0, gp=0.0, clip=0.05):
    p = torch.sigmoid(logits)
    pn = (p - clip).clamp(min=0)                   # probability shifting for negatives
    lp = y * (1 - p) ** gp * torch.log(p.clamp(min=1e-8))
    ln = (1 - y) * pn ** gn * torch.log((1 - pn).clamp(min=1e-8))
    return -(lp + ln).sum(1).mean()

def loss_fn(logits, y):
    if args.loss == 'asl':
        return asl(logits, y)
    return F.binary_cross_entropy_with_logits(logits, y, reduction='none').sum(1).mean()

model = (LinearHead() if args.head == 'linear' else JevHead()).to(dev)

@torch.no_grad()
def evaluate():
    model.eval()
    S = torch.cat([torch.stack([model(Ova[i:i+256, o], Dva[i:i+256, o], cls_va) for o in range(Ova.shape[1])]).mean(0)
                   for i in range(0, len(Ova), 256)]).cpu().numpy()
    model.train()
    return S, metrics.report(S, Yva, unseen=unseen)

steps_per_epoch = math.ceil(len(Otr) / args.bs)
total = steps_per_epoch * args.epochs
warm = max(1, int(0.05 * total))
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                          0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
S0, r0 = evaluate()
SEL = 'mAP_seen' if unseen is not None else 'mAP'       # never select on held-out labels
KEYS = ('mAP', 'mAP_head', 'mAP_middle', 'mAP_tail', 'F1_top1') + (('mAP_seen', 'mAP_unseen', 'mAP_H') if unseen else ())
curve = [dict(epoch=0, **{k: r0[k] for k in KEYS})]
print('epoch 0 (init)', curve[-1], flush=True)
best, best_S = r0[SEL] if args.head != 'linear' else -1, S0
torch.save(model.state_dict(), out / 'head.pt')
for ep in range(1, args.epochs + 1):
    perm, tl = torch.randperm(len(Otr), device=dev), 0.0
    for s in range(steps_per_epoch):
        b = perm[s * args.bs:(s + 1) * args.bs]
        loss = loss_fn(model(Otr[b, 0], Dtr[b, 0], cls_tr), Ytr[b])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); tl += loss.item()
    S, r = evaluate()
    curve.append(dict(epoch=ep, train_loss=round(tl / steps_per_epoch, 4),
                      **{k: r[k] for k in KEYS}))
    print(curve[-1], flush=True)
    if r[SEL] > best:
        best, best_S = r[SEL], S
        torch.save(model.state_dict(), out / 'head.pt')

final = metrics.report(best_S, Yva, unseen=unseen)          # threshold tuned on val here -> reused for test later
np.save(out / 'val_scores.npy', best_S)
json.dump(dict(args=vars(args), n_train=len(Otr), n_val=len(Ova), best_val=final, init_val=r0, curve=curve,
               seconds=round(time.time() - t0)), open(out / 'metrics.json', 'w'), indent=1)
print('best val', json.dumps({k: final[k] for k in ('mAP', 'mAP_head', 'mAP_middle', 'mAP_tail', 'F1_top1', 'F1_top2', 'F1_thr', 'mAP_seen', 'mAP_unseen', 'mAP_H') if k in final}))
