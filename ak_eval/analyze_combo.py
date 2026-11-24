"""Step 10: playbook x frame rate, paired on the same clips. Usage: python analyze_combo.py START N"""
import json, sys
import numpy as np
from sklearn.metrics import average_precision_score

ACE = '/home/dpham/Documents/donghungpham/phd project/ace'
start, n = int(sys.argv[1]), int(sys.argv[2])
tag = f'{start}_{start+n}'
labels = json.load(open(f'{ACE}/eval/animal_kingdom/data/action_labels.json'))
idx = {l: i for i, l in enumerate(labels)}
load = lambda p: {d['i']: d for d in map(json.loads, open(p))}
r2, r8, f8 = load(f'runs/playbook_{tag}/scores.jsonl'), load(f'runs/playbook_{tag}_fps8/scores.jsonl'), load(f'runs/fps_{tag}/scores.jsonl')
ids = sorted(set(r2) & set(r8) & set(f8)); m = len(ids)
gts = [r2[i]['gt'] for i in ids]
dur = np.array([r8[i]['duration'] for i in ids])
short = (dur < 10)[:, None]

# reproducibility: 8 fps question-only here vs step 9's run
d = np.abs(np.array([r8[i]['logits_A'] for i in ids]) - np.array([f8[i]['logits_8'] for i in ids]))
print(f'reproducibility A@8fps vs step 9: max |diff| {d.max():.4f}, top-1 agreement '
      f'{np.mean([np.argmax(r8[i]["logits_A"]) == np.argmax(f8[i]["logits_8"]) for i in ids]):.3f}\n')

S = {'A 2fps': np.array([r2[i]['logits_A'] for i in ids]), 'R 2fps': np.array([r2[i]['logits_R'] for i in ids]),
     'A 8fps': np.array([r8[i]['logits_A'] for i in ids]), 'R 8fps': np.array([r8[i]['logits_R'] for i in ids])}
S['A adapt8'] = np.where(short, S['A 8fps'], S['A 2fps'])
S['R adapt8'] = np.where(short, S['R 8fps'], S['R 2fps'])

def parse(s): return set(x.strip().lower() for x in str(s).split(',') if x.strip())
def f1em(pred, gt):                    # ACE per_sample_f1 (scripts/ab_playbook_test.py)
    p, g = parse(pred), parse(gt); tp = len(p & g)
    pr = tp/len(p) if p else 0.; rc = tp/len(g) if g else 0.
    return (2*pr*rc/(pr+rc) if pr+rc else 0.), float(p == g)
Y = np.zeros((m, len(labels)))
for r, g in enumerate(gts):
    for l in parse(g):
        if l in idx: Y[r, idx[l]] = 1
def cmap(X, rows=None):
    y, x = (Y, X) if rows is None else (Y[rows], X[rows]); act = ~np.all(y == 0, axis=0)
    return float(np.mean(average_precision_score(y[:, act], x[:, act], average=None)))
def topk(X, k): return [','.join(labels[j] for j in np.argsort(-s)[:k]) for s in X]
M = {}
for name, X in S.items():
    for k in (1, 2):
        v = np.array([f1em(p, g) for p, g in zip(topk(X, k), gts)]); M[name, k] = v
q = json.load(open(f'{ACE}/eval_new/full_R.json'))['R']; off = start - 520
assert [parse(g) for g in q['gts'][off:off+m]] == [parse(g) for g in gts]
QR = np.array([f1em(p, g) for p, g in zip(q['preds'][off:off+m], gts)])

print(f'n={m}  test[{start}:{start+m}]  ({short.mean():.0%} of clips < 10 s use 8 fps under "adapt8")\n')
print(f'{"arm":10s} {"mAP":>7s} {"F1 top1":>8s} {"EM top1":>8s} {"F1 top2":>8s}')
for name, X in S.items():
    print(f'{name:10s} {cmap(X):7.4f} {M[name,1][:,0].mean():8.4f} {M[name,1][:,1].mean():8.4f} {M[name,2][:,0].mean():8.4f}')
print(f'{"Qwen8B R":10s} {"—":>7s} {"":>8s} {QR[:,1].mean():8.4f} {QR[:,0].mean():8.4f}   (own label count, F1 in top-2 column)')

rng = np.random.default_rng(0); B = rng.integers(0, m, (20000, m))
def ci(x):
    b = x[B].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
    return f'{x.mean():+.4f} [{lo:+.4f},{hi:+.4f}] {"SIG" if lo > 0 or hi < 0 else "ns"}'
def map_ci(a, b):
    out = []
    for bb in B[:1000]:
        y = Y[bb]; act = ~np.all(y == 0, axis=0)
        out.append(np.mean(average_precision_score(y[:, act], S[a][bb][:, act], average=None))
                   - np.mean(average_precision_score(y[:, act], S[b][bb][:, act], average=None)))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return f'{cmap(S[a])-cmap(S[b]):+.4f} [{lo:+.4f},{hi:+.4f}] {"SIG" if lo > 0 or hi < 0 else "ns"}'

print('\npaired differences (F1: 20k bootstrap, mAP: 1k bootstrap)')
for a, b, why in (('R adapt8', 'R 2fps', 'does 8 fps still help WITH the playbook?'),
                  ('R adapt8', 'A adapt8', 'does the playbook still help AT 8 fps?'),
                  ('R adapt8', 'A 2fps', 'both vs baseline')):
    print(f'  {a} - {b:9s} F1top1 {ci(M[a,1][:,0]-M[b,1][:,0])}   F1top2 {ci(M[a,2][:,0]-M[b,2][:,0])}   mAP {map_ci(a, b)}   <- {why}')
print(f'  R adapt8 top2 - Qwen8B R   F1 {ci(M["R adapt8",2][:,0]-QR[:,0])}')
print(f'  R adapt8 top1 - Qwen8B R   F1 {ci(M["R adapt8",1][:,0]-QR[:,0])}   EM {ci(M["R adapt8",1][:,1]-QR[:,1])}')

print('\nF1 top1 by clip length:')
print(f'{"duration":9s} {"n":>4s} ' + ' '.join(f'{k:>9s}' for k in ('A 2fps', 'R 2fps', 'A adapt8', 'R adapt8')))
for a, b in ((0, 2), (2, 4), (4, 10), (10, 1e9)):
    sel = (dur >= a) & (dur < b)
    print(f'{(f"{a}-{b}s" if b < 1e9 else f">={a}s"):9s} {sel.sum():4d} '
          + ' '.join(f'{M[k,1][sel,0].mean():9.4f}' for k in ('A 2fps', 'R 2fps', 'A adapt8', 'R adapt8')))
