"""Step 29: MammalNet 12-behaviour zero-shot results — VideoJev-4B (order 0) vs generative Qwen3.5-4B (order 0).
Same clips for both (intersection). Metrics: top-1 accuracy, mean per-class accuracy, per-class mAP (12 classes,
one-vs-rest AP), paired clip bootstrap (1,000) for VideoJev − generative. Speed from the logged per-clip times.
Usage: python mn_eval.py -> prints, writes runs/mn_eval.json
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
HERE = Path(__file__).resolve().parent
z = {json.loads(l)['clip_id']: json.loads(l) for l in open(HERE / 'runs/mn_zs/scores.jsonl')}
g = {json.loads(l)['clip_id']: json.loads(l) for l in open(HERE / 'runs/mn_gen/scores.jsonl')}
ids = sorted(set(z) & set(g))
y = np.array([z[c]['label'] for c in ids]); C = 12
S = {'VideoJev-4B zero-shot (order 0)': np.array([z[c]['logits'][0] for c in ids]),
     'VideoJev-4B zero-shot (3 orders avg)': np.array([np.mean(z[c]['logits'], 0) for c in ids]),
     'generative Qwen3.5-4B, sum log-prob': np.array([g[c]['sum'] for c in ids]),
     'generative Qwen3.5-4B, mean log-prob': np.array([g[c]['mean'] for c in ids])}
Y = np.eye(C)[y]
def m(s, idx=slice(None)):
    s, yy, YY = s[idx], y[idx], Y[idx]
    pred = s.argmax(1)
    keep = YY.sum(0) > 0
    return dict(top1=float((pred == yy).mean()),
                mean_class_acc=float(np.mean([(pred[yy == c] == c).mean() for c in range(C) if (yy == c).any()])),
                mAP=float(np.mean(average_precision_score(YY[:, keep], s[:, keep], average=None))))
res = dict(n_clips=len(ids), n_zs=len(z), n_gen=len(g), class_counts=np.bincount(y, minlength=C).tolist(), rows={})
for n, s in S.items():
    res['rows'][n] = m(s)
    print(f'{n:40s} top-1 {res["rows"][n]["top1"]*100:5.1f}  mean-class-acc {res["rows"][n]["mean_class_acc"]*100:5.1f}  mAP {res["rows"][n]["mAP"]*100:5.1f}')
rng = np.random.default_rng(0)
a, b = S['VideoJev-4B zero-shot (order 0)'], S['generative Qwen3.5-4B, sum log-prob']
boot = {k: [] for k in ('top1', 'mean_class_acc', 'mAP')}
for _ in range(1000):
    idx = rng.integers(0, len(ids), len(ids))
    ra, rb = m(a, idx), m(b, idx)
    for k in boot:
        boot[k].append(ra[k] - rb[k])
res['bootstrap_VJ_minus_gen_sum'] = {k: dict(diff=res['rows']['VideoJev-4B zero-shot (order 0)'][k] - res['rows']['generative Qwen3.5-4B, sum log-prob'][k],
                                             ci95=np.percentile(v, [2.5, 97.5]).tolist()) for k, v in boot.items()}
print('VJ - gen(sum):', {k: f'{v["diff"]*100:+.1f} [{v["ci95"][0]*100:+.1f}, {v["ci95"][1]*100:+.1f}]' for k, v in res['bootstrap_VJ_minus_gen_sum'].items()})
names = [l.split('\t')[0] for l in open('/home/dpham/Documents/donghungpham/data/mammalnet_ann/annotation/behavior_to_id.txt')]
res['per_class_acc'] = {names[c]: {n: float((s.argmax(1)[y == c] == c).mean()) for n, s in S.items() if 'mean log-prob' not in n} for c in range(C) if (y == c).any()}
tz = np.array([z[c]['t'] for c in ids]); tg = np.array([g[c]['t_prefix'] + g[c]['t_score'] for c in ids])
res['speed'] = dict(vj_mean=float(tz.mean()), vj_median=float(np.median(tz)), gen_mean=float(tg.mean()), gen_median=float(np.median(tg)),
                    note='VideoJev time = encode + 3 forwards (3 name orders; MN_ORDERS=1 edit did not reach the already-running runner); gen = prefix + 12 branched names; GPU not shared (sequential jobs)')
print('speed s/clip: VJ mean %.2f median %.2f | gen mean %.2f median %.2f' % (tz.mean(), np.median(tz), tg.mean(), np.median(tg)))
print('per-class acc (VJ, gen):', {k: tuple(round(x, 2) for x in v.values()) for k, v in res['per_class_acc'].items()})
# clips the generative model could not fit (prefix OOM) and VideoJev on the full set
sk = [json.loads(l)['clip_id'] for l in open(HERE / 'runs/mn_gen/skipped_oom.jsonl')] if (HERE / 'runs/mn_gen/skipped_oom.jsonl').exists() else []
za = sorted(z); ya = np.array([z[c]['label'] for c in za]); pa = np.array([z[c]['logits'][0] for c in za]).argmax(1)
res['vj_all_clips'] = dict(n=len(za), top1=float((pa == ya).mean()))
if sk:
    ys = np.array([z[c]['label'] for c in sk]); ps = np.array([z[c]['logits'][0] for c in sk]).argmax(1)
    res['vj_on_gen_skipped'] = dict(n=len(sk), top1=float((ps == ys).mean()), min_tokens=min(z[c]['tokens'] for c in sk))
print('VJ all clips:', res['vj_all_clips'], '| VJ on gen-skipped:', res.get('vj_on_gen_skipped'))
# by clip length (VideoJev token count), both models, common clips
tok = np.array([z[c]['tokens'] for c in ids]); res['by_tokens'] = {}
for lo, hi in ((0, 20000), (20000, 85000), (85000, 10**9)):
    mm = (tok >= lo) & (tok < hi)
    res['by_tokens'][f'[{lo},{hi})'] = dict(n=int(mm.sum()), vj=float((a[mm].argmax(1) == y[mm]).mean()), gen=float((b[mm].argmax(1) == y[mm]).mean()))
print('by tokens:', {k: (v['n'], round(v['vj']*100, 1), round(v['gen']*100, 1)) for k, v in res['by_tokens'].items()})
# confusion: most frequent gen predictions
res['pred_hist'] = {n: np.bincount(s_.argmax(1), minlength=C).tolist() for n, s_ in (('vj', a), ('gen', b))}
print('pred hist vj ', res['pred_hist']['vj']); print('pred hist gen', res['pred_hist']['gen']); print('true       ', np.bincount(y, minlength=C).tolist())
json.dump(res, open(HERE / 'runs/mn_eval.json', 'w'), indent=1)
