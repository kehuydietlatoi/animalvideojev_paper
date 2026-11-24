"""Paired analysis: VideoJev with/without the VACE playbook vs Qwen3-VL-8B arms A/R on the same clips."""
import json, sys
import numpy as np
from sklearn.metrics import average_precision_score

ACE = '/home/dpham/Documents/donghungpham/phd project/ace'
run, start = sys.argv[1], int(sys.argv[2])          # run dir, first test index (pool starts at 520)
labels = json.load(open(f'{ACE}/eval/animal_kingdom/data/action_labels.json'))
recs = sorted((json.loads(l) for l in open(f'{run}/scores.jsonl')), key=lambda d: d['i'])
n = len(recs)

# --- project definitions, verbatim from scripts/ab_playbook_test.py ---
def parse_labels(s):
    return set(x.strip().lower() for x in str(s).split(",") if x.strip())
def per_sample_f1(pred, gt):
    p, g = parse_labels(pred), parse_labels(gt)
    tp = len(p & g)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return f1, prec, rec, (1.0 if p == g else 0.0), len(p)

idx = {l: i for i, l in enumerate(labels)}
Y = np.zeros((n, len(labels)))
for r, d in enumerate(recs):
    for l in parse_labels(d['gt']):
        if l in idx:
            Y[r, idx[l]] = 1
gts = [d['gt'] for d in recs]

def cmap(S):
    act = ~np.all(Y == 0, axis=0)
    return float(np.mean(average_precision_score(Y[:, act], S[:, act], average=None)))

arms = {}
for arm in ('A', 'R'):
    S = np.array([d[f'logits_{arm}'] for d in recs])
    for k in (1, 2):
        preds = [','.join(labels[j] for j in np.argsort(-s)[:k]) for s in S]
        arms[f'VJ-{arm} top{k}'] = dict(preds=preds, S=S)
# Qwen3-VL-8B frozen arms on the identical clips (pool index = test index - 520)
off = start - 520
for name, f in (('Qwen8B-A zero-shot', 'full_A.json'), ('Qwen8B-R playbook', 'full_R.json')):
    d = json.load(open(f'{ACE}/eval_new/{f}')); d = d[list(d)[0]]
    assert [parse_labels(g) for g in d['gts'][off:off+n]] == [parse_labels(g) for g in gts], 'clip misalignment'
    arms[name] = dict(preds=d['preds'][off:off+n], S=None)

f1s = {}
print(f'n={n} clips, test[{start}:{start+n}]\n')
print(f'{"arm":22s} {"F1":>7s} {"EM":>7s} {"labels/clip":>12s} {"mAP(scores)":>12s}')
for name, a in arms.items():
    m = np.array([per_sample_f1(p, g) for p, g in zip(a['preds'], gts)])
    f1s[name] = m[:, 0]
    mp = f'{cmap(a["S"]):12.4f}' if a['S'] is not None and 'top1' in name else ' ' * 12
    print(f'{name:22s} {m[:,0].mean():7.4f} {m[:,3].mean():7.4f} {m[:,4].mean():12.2f} {mp}')

rng = np.random.default_rng(0)
B = rng.integers(0, n, (20000, n))
def ci(x):
    b = x[B].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
    return f'{x.mean():+.4f} [{lo:+.4f},{hi:+.4f}] {"SIG" if lo > 0 or hi < 0 else "ns"}'
print('\npaired F1 differences (20k bootstrap):')
for a, b in (('VJ-R top2', 'VJ-A top2'), ('VJ-R top1', 'VJ-A top1'),
             ('VJ-A top2', 'Qwen8B-A zero-shot'), ('VJ-R top2', 'Qwen8B-R playbook'), ('VJ-A top2', 'Qwen8B-R playbook')):
    print(f'  {a:10s} - {b:20s} {ci(f1s[a] - f1s[b])}')
SA, SR = arms['VJ-A top1']['S'], arms['VJ-R top1']['S']
bm = []
for b in B[:1000]:
    Yb = Y[b]; act = ~np.all(Yb == 0, axis=0)
    bm.append(np.mean(average_precision_score(Yb[:, act], SR[b][:, act], average=None))
              - np.mean(average_precision_score(Yb[:, act], SA[b][:, act], average=None)))
lo, hi = np.percentile(bm, [2.5, 97.5])
print(f'  mAP  VJ-R - VJ-A                 {cmap(SR)-cmap(SA):+.4f} [{lo:+.4f},{hi:+.4f}] {"SIG" if lo > 0 or hi < 0 else "ns"}')
fams = np.array([d['family'] for d in recs])
print('\nper family F1 (top2):  family  n  VJ-A  VJ-R  diff')
for fam in sorted(set(fams)):
    m = fams == fam
    print(f'  {fam:12s} {m.sum():4d} {f1s["VJ-A top2"][m].mean():.3f} {f1s["VJ-R top2"][m].mean():.3f} {(f1s["VJ-R top2"]-f1s["VJ-A top2"])[m].mean():+.3f}')
