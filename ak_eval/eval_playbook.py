"""Step 21: does adding the ACE playbook to the prompt at TEST time help already-trained heads? (no retraining)

Compares, on the same 2,417 val clips and the same name order (order 0):
  plain    = cache/val_o3, order 0 only (question only)
  playbook = cache/val_pb_o1 (family playbook + question)
Heads (weights loaded as trained, unchanged): zero-shot VideoJev head; closed-set A / linear / hybrid (steps 15-16);
seed-0 open-vocab u_A / u_hyb / u_linear (step 18; seen/unseen/H reported).
Paired bootstrap (1,000 resamples of clips) for the playbook - plain difference.
Usage: python eval_playbook.py  -> prints a table, writes runs/head/playbook_eval.json
"""
import json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
from sklearn.metrics import average_precision_score
import metrics

HERE = Path(__file__).resolve().parent
dev = 'cuda'

def load(d, order):
    d = HERE / 'cache' / d
    meta = json.load(open(d / 'meta.json'))
    man = {json.loads(l)['clip_id']: json.loads(l) for l in open(meta['manifest'])}
    Y = metrics.labels_matrix([man[c] for c in meta['clip_ids']])
    O = torch.from_numpy(np.load(d / 'options.npy', mmap_mode='r')[:, order])
    D = torch.from_numpy(np.load(d / 'decide.npy', mmap_mode='r')[:, order])
    return O, D, Y, meta['clip_ids']

def vj_head():
    repo = HERE.parent / 'models/VideoJev-4B'
    idx = json.load(open(repo / 'model.safetensors.index.json'))['weight_map']
    sd = {}
    for k in ('q.weight', 'q.bias', 'k.weight', 'k.bias', 'bias'):
        with safe_open(repo / idx['head.' + k], 'pt') as f:
            sd[k] = f.get_tensor('head.' + k)
    return sd

@torch.no_grad()
def score(sd, O, D):
    sd = {k: v.to(dev).float() for k, v in sd.items()}
    out = []
    for i in range(0, len(O), 256):
        d = D[i:i + 256].to(dev).float()
        if 'fc.weight' in sd:
            s = d @ sd['fc.weight'].T + sd['fc.bias']
        else:
            o = O[i:i + 256].to(dev).float()
            k = F.normalize(o @ sd['k.weight'].T + sd['k.bias'], dim=-1)
            q = F.normalize(d @ sd['q.weight'].T + sd['q.bias'], dim=-1)
            scale = sd['log_scale'].exp() if 'log_scale' in sd else 10.0
            s = torch.einsum('bcd,bd->bc', k, q) * scale + sd['bias']
            if 'lin.weight' in sd:
                s = s + (d @ sd['lin.weight'].T + sd['lin.bias']) * sd.get('seen', torch.ones(s.shape[1], device=dev))
        out.append(s.cpu())
    return torch.cat(out).numpy()

def summary(S, Y, unseen=None):
    r = {'mAP': metrics.get_map(S, Y)[0]}
    for g in ('head', 'middle', 'tail'):
        r[f'mAP_{g}'] = metrics.get_map(S, Y, metrics.SEG == g)[0]
    r['microAP'] = float(average_precision_score(Y.ravel(), S.ravel()))
    r['F1_top1'], r['F1_top2'] = metrics.f1_topk(S, Y, 1), metrics.f1_topk(S, Y, 2)
    if unseen is not None:
        u = np.zeros(S.shape[1], bool); u[unseen] = True
        r['seen'], r['unseen'] = metrics.get_map(S, Y, ~u)[0], metrics.get_map(S, Y, u)[0]
        r['H'] = 2 * r['seen'] * r['unseen'] / (r['seen'] + r['unseen'])
    return r

Op, Dp, Y, ids_p = load('val_o3', 0)
Ob, Db, Yb, ids_b = load('val_pb_o1', 0)
assert ids_p == ids_b and (Y == Yb).all()
unseen0 = json.load(open(HERE / 'manifests/phase1/unseen_seed0.json'))['unseen_ids']
heads = {'zero-shot VideoJev head': (vj_head(), None)}
for name, run, us in (('A: Jev head', 'A_bce_e40_lr1e-3', None), ('fixed linear head', 'linear_asl_e40', None),
                      ('hybrid', 'b_hyb_bce_lr1e-3', None),
                      ('zero-shot (seed-0 view)', None, unseen0), ('u_A seed 0', 'u_A_s0', unseen0),
                      ('u_hyb seed 0', 'u_hyb_s0', unseen0), ('u_linear seed 0', 'u_linear_s0', unseen0)):
    heads[name] = ((vj_head() if run is None else torch.load(HERE / 'runs/head' / run / 'head.pt', map_location='cpu')), us)

rng = np.random.default_rng(0)
B = rng.integers(0, len(Y), (1000, len(Y)))
res = {}
for name, (sd, us) in heads.items():
    Sp, Sb = score(sd, Op, Dp), score(sd, Ob, Db)
    a, b = summary(Sp, Y, us), summary(Sb, Y, us)
    key = 'unseen' if us is not None else 'mAP'
    def m(S, idx):
        if us is None:
            return metrics.get_map(S[idx], Y[idx])[0]
        u = np.zeros(S.shape[1], bool); u[us] = True
        return metrics.get_map(S[idx], Y[idx], u)[0]
    diffs = np.array([m(Sb, bb) - m(Sp, bb) for bb in B[:300]])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    res[name] = dict(plain=a, playbook=b, key=key, diff=b[key] - a[key], ci95=[lo, hi], sig=bool(lo > 0 or hi < 0))
    cols = ('mAP', 'mAP_tail', 'microAP', 'F1_top1') + (('seen', 'unseen', 'H') if us is not None else ())
    print(f'{name:26s} ' + '  '.join(f'{c} {a[c]*100:5.1f}->{b[c]*100:5.1f}' for c in cols) +
          f'   Δ{key} {res[name]["diff"]*100:+.1f} [{lo*100:+.1f},{hi*100:+.1f}] {"SIG" if res[name]["sig"] else "ns"}', flush=True)
json.dump(res, open(HERE / 'runs/head/playbook_eval.json', 'w'), indent=1)
