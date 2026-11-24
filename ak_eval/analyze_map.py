"""Official AK mAP (SlowFast get_map) on map_test.py output: overall + head/middle/tail, floors, per family."""
import json, sys
import numpy as np
from sklearn.metrics import average_precision_score

run = sys.argv[1] if len(sys.argv) > 1 else 'runs/map_official_adapt8'
acts = json.load(open('manifests/ak_official_actions.json'))
recs = [json.loads(l) for l in open(f'{run}/scores.jsonl')]
S = np.array([d['logits'] for d in recs])
Y = np.zeros_like(S)
for i, d in enumerate(recs):
    Y[i, [int(x) for x in d['label_ids'].split(',')]] = 1

def get_map(preds, labels, cols=None):          # official AK / SlowFast get_map (+ optional class subset)
    if cols is not None:
        preds, labels = preds[:, cols], labels[:, cols]
    keep = ~np.all(labels == 0, axis=0)
    return float(np.mean(average_precision_score(labels[:, keep], preds[:, keep], average=None))), int(keep.sum())

seg = np.array([a['segment'] for a in acts])
rep = {'n_clips': len(recs), 'clips_at_8fps': int(sum(d['fps'] == 8 for d in recs))}
rep['mAP_overall'], rep['active_classes'] = get_map(S, Y)
for s in ('head', 'middle', 'tail'):
    rep[f'mAP_{s}'], rep[f'active_{s}'] = get_map(S, Y, seg == s)
rep['floor_predict_nothing'] = get_map(np.zeros_like(S), Y)[0]
rep['floor_random_scores'] = get_map(np.random.default_rng(0).random(S.shape), Y)[0]
fams = np.array([d['family'] for d in recs])
rep['per_family'] = {f: dict(n=int((fams == f).sum()), mAP=round(get_map(S[fams == f], Y[fams == f])[0], 4))
                     for f in sorted(set(fams))}
print(json.dumps(rep, indent=1))
json.dump(rep, open(f'{run}/metrics.json', 'w'), indent=1)
