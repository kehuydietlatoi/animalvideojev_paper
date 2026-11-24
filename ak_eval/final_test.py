"""Step 24: the single final evaluation on the official AK test split (6,096 clips; labels used for the first time).

Heads are loaded exactly as trained (no change after seeing test). Scores = mean over the 3 cached name orders (same
protocol as val). The F1 threshold of each head is tuned on VAL (val_o3, same scoring) and applied unchanged on test.
Rows:
  zero-shot VideoJev head | A: Jev head (A_bce_e40_lr1e-3) | fixed linear head (linear_asl_e40) |
  hybrid recipe seeds 0/1/2 (c_ep80, c_ep80_s1, c_ep80_s2) -> mean +- std; + seed ensemble (score average, extra row)
  generative Qwen3.5-4B (sum log-prob, order 0 only) if runs/gen_test/scores.jsonl exists (flagged if partial).
Also: val sanity (recomputed val mAP must equal metrics.json best_val), paired clip bootstrap (1,000) for
hybrid(seed mean of mAP) - linear and hybrid - zero-shot.
Usage: python final_test.py  -> prints table, writes runs/final_test.json
"""
import json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import metrics
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
dev = 'cuda'

def load_meta(d):
    d = HERE / 'cache' / d
    meta = json.load(open(d / 'meta.json'))
    man = {json.loads(l)['clip_id']: json.loads(l) for l in open(meta['manifest'])}
    bad = json.load(open(d / 'bad.json')) if (d / 'bad.json').exists() else {}
    keep = np.array([c not in bad for c in meta['clip_ids']])
    Y = metrics.labels_matrix([man[c] for c in meta['clip_ids']])
    return d, meta, keep, Y

@torch.no_grad()
def score_all(cache, heads):
    d, meta, keep, Y = load_meta(cache)
    O_mm, D_mm = np.load(d / 'options.npy', mmap_mode='r'), np.load(d / 'decide.npy', mmap_mode='r')
    idx = np.where(keep)[0]
    sds = {n: {k: v.to(dev).float() for k, v in sd.items()} for n, sd in heads.items()}
    out = {n: [] for n in heads}
    for a in range(0, len(idx), 128):
        ii = idx[a:a + 128]
        O = torch.from_numpy(np.ascontiguousarray(O_mm[ii])).to(dev).float()   # [b, orders, C, H]
        D = torch.from_numpy(np.ascontiguousarray(D_mm[ii])).to(dev).float()   # [b, orders, H]
        for n, sd in sds.items():
            ss = []
            for o in range(O.shape[1]):
                d_, o_ = D[:, o], O[:, o]
                if 'fc.weight' in sd:
                    s = d_ @ sd['fc.weight'].T + sd['fc.bias']
                else:
                    k = F.normalize(o_ @ sd['k.weight'].T + sd['k.bias'], dim=-1, eps=1e-6)
                    q = F.normalize(d_ @ sd['q.weight'].T + sd['q.bias'], dim=-1, eps=1e-6)
                    s = torch.einsum('bcd,bd->bc', k, q) * (sd['log_scale'].exp() if 'log_scale' in sd else 10.0) + sd['bias']
                    if 'lin.weight' in sd:
                        s = s + (d_ @ sd['lin.weight'].T + sd['lin.bias']) * sd['seen']
                ss.append(s)
            out[n].append(torch.stack(ss).mean(0).cpu())
    ids = [meta['clip_ids'][i] for i in idx]
    return {n: torch.cat(v).numpy() for n, v in out.items()}, Y[idx], ids

def vj_head():                                              # VideoJev-4B's own trained head (zero-shot)
    repo = HERE.parent / 'models/VideoJev-4B'
    idx = json.load(open(repo / 'model.safetensors.index.json'))['weight_map']
    sd = {}
    for k in ('q.weight', 'q.bias', 'k.weight', 'k.bias', 'bias'):
        with safe_open(repo / idx['head.' + k], 'pt') as f:
            sd[k] = f.get_tensor('head.' + k)
    return sd

RUNS = {'A: Jev head': 'A_bce_e40_lr1e-3', 'fixed linear head': 'linear_asl_e40',
        'hybrid s0': 'c_ep80', 'hybrid s1': 'c_ep80_s1', 'hybrid s2': 'c_ep80_s2'}
heads = {'zero-shot VideoJev head': vj_head()}
for n, r in RUNS.items():
    heads[n] = torch.load(HERE / 'runs/head' / r / 'head.pt', map_location='cpu')

Sv, Yv, _ = score_all('val_o3', heads)
St, Yt, test_ids = score_all('test_o3', heads)
Sv['hybrid ensemble'] = np.mean([Sv[f'hybrid s{s}'] for s in range(3)], 0)
St['hybrid ensemble'] = np.mean([St[f'hybrid s{s}'] for s in range(3)], 0)

res = {'n_test': len(Yt), 'active_test_classes': int((Yt.sum(0) > 0).sum()), 'rows': {}, 'val_sanity': {}}
for n, r in RUNS.items():                                   # val sanity: must reproduce training-time best_val
    ref = json.load(open(HERE / 'runs/head' / r / 'metrics.json'))['best_val']['mAP']
    res['val_sanity'][n] = (round(metrics.get_map(Sv[n], Yv)[0], 4), ref)
print('val sanity (recomputed, stored):', res['val_sanity'], flush=True)

for n in St:
    thr, _ = metrics.tune_threshold(Sv[n], Yv)
    res['rows'][n] = dict(val=metrics.report(Sv[n], Yv, thr=thr), test=metrics.report(St[n], Yt, thr=thr))

gen = HERE / 'runs/gen_test/scores.jsonl'
if gen.exists():                                            # generative: order 0 only, sum; threshold from gen val[0:600]
    g = {json.loads(l)['clip_id']: json.loads(l) for l in open(gen)}
    m = np.array([c in g for c in test_ids])
    Sg = np.array([g[c]['sum'] for c, k in zip(test_ids, m) if k])
    gv = [json.loads(l) for l in open(HERE / 'runs/gen_val/scores.jsonl')]
    thr, _ = metrics.tune_threshold(np.array([r['sum'] for r in gv]), metrics.labels_matrix(gv))
    rows = dict(test=metrics.report(Sg, Yt[m], thr=thr), n=int(m.sum()), partial=bool(m.sum() < len(m)),
                median_s_per_clip=float(np.median([g[c]['t_prefix'] + g[c]['t_score'] for c in g])))
    for n in ('zero-shot VideoJev head', 'hybrid ensemble'):   # same-clip comparison if partial
        rows[f'same_clips::{n}'] = metrics.report(St[n][m], Yt[m], thr=res['rows'][n]['test']['thr'])
    res['rows']['generative Qwen3.5-4B (sum, order 0)'] = rows

hyb = [res['rows'][f'hybrid s{s}']['test'] for s in range(3)]
res['hybrid_mean_std'] = {k: (round(float(np.mean([h[k] for h in hyb])), 4), round(float(np.std([h[k] for h in hyb], ddof=1)), 4))
                          for k in ('mAP', 'mAP_head', 'mAP_middle', 'mAP_tail', 'microAP', 'F1_top1', 'F1_top2', 'F1_thr')}

rng = np.random.default_rng(0)
B = rng.integers(0, len(Yt), (1000, len(Yt)))
def boot(a, b):
    d = np.array([metrics.get_map(St[a][bb], Yt[bb])[0] - metrics.get_map(St[b][bb], Yt[bb])[0] for bb in B])
    return dict(diff=round(float(metrics.get_map(St[a], Yt)[0] - metrics.get_map(St[b], Yt)[0]), 4),
                ci95=[round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])])
def boot_ci(a):
    v = np.array([metrics.get_map(St[a][bb], Yt[bb])[0] for bb in B])
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
res['bootstrap'] = {'hybrid s0 - fixed linear head': boot('hybrid s0', 'fixed linear head'),
                    'hybrid s0 - zero-shot': boot('hybrid s0', 'zero-shot VideoJev head'),
                    'hybrid s0 test mAP ci95': boot_ci('hybrid s0'),
                    'fixed linear test mAP ci95': boot_ci('fixed linear head')}

np.save(HERE / 'runs/final_test_scores_hybrid_ens.npy', St['hybrid ensemble'])
json.dump(res, open(HERE / 'runs/final_test.json', 'w'), indent=1)
cols = ('mAP', 'mAP_head', 'mAP_middle', 'mAP_tail', 'microAP', 'F1_top1', 'F1_top2', 'F1_thr')
print(f'{"TEST":28s}' + ''.join(f'{c:>11s}' for c in cols))
for n, r in res['rows'].items():
    t = r['test']
    print(f'{n:28s}' + ''.join(f'{t[c]*100:11.1f}' for c in cols) + (f'   (n={r["n"]}, partial)' if r.get('partial') else ''))
print('hybrid mean+-std:', {k: f'{v[0]*100:.1f}+-{v[1]*100:.1f}' for k, v in res['hybrid_mean_std'].items()})
print('bootstrap:', res['bootstrap'])
