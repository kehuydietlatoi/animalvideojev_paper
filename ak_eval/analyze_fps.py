"""Paired analysis of the fps sweep against the saved 2 fps baseline (same clips, question, options)."""
import json, sys
import numpy as np
from sklearn.metrics import average_precision_score

ACE = '/home/dpham/Documents/donghungpham/phd project/ace'
start, n = int(sys.argv[1]), int(sys.argv[2])
labels = json.load(open(f'{ACE}/eval/animal_kingdom/data/action_labels.json'))
idx = {l: i for i, l in enumerate(labels)}
base = {d['i']: d for d in map(json.loads, open(f'runs/playbook_{start}_{start+n}/scores.jsonl'))}
recs = sorted((json.loads(l) for l in open(f'runs/fps_{start}_{start+n}/scores.jsonl')), key=lambda d: d['i'])
m = len(recs)
fpss = sorted({k.split('_')[1] for k in recs[0] if k.startswith('logits_')}, key=float)

def parse(s): return set(x.strip().lower() for x in str(s).split(',') if x.strip())
def f1(pred, gt):                       # project per-sample F1 (scripts/ab_playbook_test.py)
    p, g = parse(pred), parse(gt); tp = len(p & g)
    pr = tp/len(p) if p else 0.; rc = tp/len(g) if g else 0.
    return 2*pr*rc/(pr+rc) if pr+rc else 0.
Y = np.zeros((m, len(labels)))
for r, d in enumerate(recs):
    for l in parse(d['gt']):
        if l in idx: Y[r, idx[l]] = 1
dur = np.array([d['duration'] for d in recs])
S = {'2': np.array([base[d['i']]['logits_A'] for d in recs])}
for f in fpss:
    S[f] = np.array([d[f'logits_{f}'] for d in recs])
for f in fpss:                          # adaptive: high fps only for short clips, 2 fps otherwise
    S[f'2|{f}<10s'] = np.where((dur < 10)[:, None], S[f], S['2'])

def cmap(X, rows=slice(None)):
    y, x = Y[rows], X[rows]; act = ~np.all(y == 0, axis=0)
    return float(np.mean(average_precision_score(y[:, act], x[:, act], average=None)))
def f1s(X, k):
    return np.array([f1(','.join(labels[j] for j in np.argsort(-s)[:k]), d['gt']) for s, d in zip(X, recs)])

rng = np.random.default_rng(0); B = rng.integers(0, m, (20000, m))
def ci(x):
    b = x[B].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
    return f'{x.mean():+.4f} [{lo:+.4f},{hi:+.4f}] {"SIG" if lo > 0 or hi < 0 else "ns"}'
def map_ci(X):
    d = []
    for b in B[:1000]:
        y = Y[b]; act = ~np.all(y == 0, axis=0)
        d.append(np.mean(average_precision_score(y[:, act], X[b][:, act], average=None))
                 - np.mean(average_precision_score(y[:, act], S['2'][b][:, act], average=None)))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f'[{lo:+.4f},{hi:+.4f}] {"SIG" if lo > 0 or hi < 0 else "ns"}'

print(f'n={m} clips test[{start}:{start+m}]   clip duration median {np.median(dur):.1f}s, '
      f'{(dur < 10).mean():.0%} under 10 s\n')
print(f'{"fps":12s} {"mAP":>7s} {"F1 top1":>8s} {"F1 top2":>8s}   d-mAP vs 2fps (95% CI)        d-F1top1 vs 2fps (95% CI)')
F = {k: (f1s(X, 1), f1s(X, 2)) for k, X in S.items()}
for k, X in S.items():
    line = f'{k:12s} {cmap(X):7.4f} {F[k][0].mean():8.4f} {F[k][1].mean():8.4f}'
    if k != '2':
        line += f'   {cmap(X)-cmap(S["2"]):+.4f} {map_ci(X):18s}   {ci(F[k][0]-F["2"][0])}'
    print(line)

print('\nF1 top1 by clip length:')
bins = [(0, 2), (2, 4), (4, 8), (8, 1e9)]
print(f'{"duration":10s} {"n":>4s} ' + ' '.join(f'{f+"fps":>8s}' for f in ['2'] + fpss))
for a, b in bins:
    sel = (dur >= a) & (dur < b)
    print(f'{(f"{a}-{b}s" if b < 1e9 else f">={a}s"):10s} {sel.sum():4d} ' + ' '.join(f'{F[f][0][sel].mean():8.4f}' for f in ['2'] + fpss))
