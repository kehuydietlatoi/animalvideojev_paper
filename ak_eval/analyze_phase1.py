"""Analyze runs/phase1_zs_val: fps choice on val (per duration bin) and candidate-order sensitivity."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import metrics

run = Path(__file__).resolve().parent / 'runs' / (sys.argv[1] if len(sys.argv) > 1 else 'phase1_zs_val')
rows = [json.loads(l) for l in open(run / 'scores.jsonl')]
Y = metrics.labels_matrix(rows)
dur = np.array([r['duration'] for r in rows])
L = {k: np.array([r[k] for r in rows]) for k in rows[0] if k.startswith('logits_')}
FPS = sorted({k.split('_')[1] for k in L}, key=float)
rep = {'n_clips': len(rows), 'short_frac(<10s)': round(float((dur < 10).mean()), 3)}

# 1. every fps x order, all clips
rep['grid'] = {k[7:]: metrics.report(v, Y) for k, v in L.items()}

# 2. fps per duration bin (order A); mAP restricted to the bin's clips
bins = {'<10s': dur < 10, '>=10s': dur >= 10}
rep['by_bin'] = {b: {f: metrics.get_map(L[f'logits_{f}_A'][m], Y[m])[0] for f in FPS} for b, m in bins.items()}
best = {b: max(d, key=d.get) for b, d in rep['by_bin'].items()}
rep['chosen_fps'] = best
def adaptive(o):
    return np.where((dur < 10)[:, None], L[f'logits_{best["<10s"]}_{o}'], L[f'logits_{best[">=10s"]}_{o}'])
SA, SB = adaptive('A'), adaptive('B')
rep['adaptive_A'], rep['adaptive_B'] = metrics.report(SA, Y), metrics.report(SB, Y)
rep['adaptive_mean_AB'] = metrics.report((SA + SB) / 2, Y)

# 3. order sensitivity at the chosen setting
rho = [spearmanr(a, b)[0] for a, b in zip(SA, SB)]
rep['order_per_clip_spearman'] = dict(median=round(float(np.median(rho)), 3), p10=round(float(np.percentile(rho, 10)), 3))
rep['order_top1_agree'] = round(float((SA.argmax(1) == SB.argmax(1)).mean()), 3)
rng = np.random.default_rng(0)
diffs = []
for _ in range(500):
    b = rng.integers(0, len(rows), len(rows))
    diffs.append(metrics.get_map(SA[b], Y[b])[0] - metrics.get_map(SB[b], Y[b])[0])
lo, hi = np.percentile(diffs, [2.5, 97.5])
rep['order_mAP_A_minus_B'] = dict(diff=round(rep['adaptive_A']['mAP'] - rep['adaptive_B']['mAP'], 4),
                                  ci95=[round(lo, 4), round(hi, 4)], sig=bool(lo > 0 or hi < 0))
print(json.dumps(rep, indent=1))
json.dump(rep, open(run / 'metrics.json', 'w'), indent=1)
