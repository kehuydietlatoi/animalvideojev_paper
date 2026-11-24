"""Audit how ACE's reported 'mAP' relates to the official Animal Kingdom mAP."""
import io, json, sys, contextlib
import numpy as np
ACE = '/home/dpham/Documents/donghungpham/phd project/ace'
sys.path.insert(0, ACE)
from eval.animal_kingdom.data_processor import DataProcessor
dp = DataProcessor('animal_kingdom_action', action_labels_path=f'{ACE}/eval/animal_kingdom/data/action_labels.json')
def q(p, g):
    with contextlib.redirect_stdout(io.StringIO()):
        return dp.evaluate_accuracy(p, g)

gt = [json.loads(l)['action_labels'] for l in open(f'{ACE}/eval/animal_kingdom/data/train_400_linux.jsonl')]
R = f'{ACE}/results_v5_400samples/ace_run_20260506_115631_animal_kingdom_action_online'
online = list(gt)                                   # correct samples: prediction == GT
for e in json.load(open(f'{R}/test_results.json'))['test_error_log']['errors']:
    assert e['ground_truth'] == gt[e['global_index']]
    online[e['global_index']] = e['prediction']
initial = list(gt)
for e in json.load(open(f'{R}/initial_test_results.json'))['error_log']['errors']:
    assert e['ground_truth'] == gt[e['index']]
    initial[e['index']] = e['prediction']

def windowed(p, w=10):   # exactly how ACE online aggregates: size-weighted mean of per-window mAP
    s = [q(p[i:i+w], gt[i:i+w]) * len(gt[i:i+w]) for i in range(0, len(gt), w)]
    return sum(s) / len(gt)

from collections import Counter
most = Counter(l for g in gt for l in g.split(',')).most_common(1)[0][0]
rows = {
  'ACE online predictions':          online,
  'ACE initial predictions':         initial,
  'NULL: predict nothing':            [''] * len(gt),
  f'NULL: always "{most}"':          [most] * len(gt),
  'NULL: random label':              [dp.action_labels[i] for i in np.random.default_rng(0).integers(0, len(dp.action_labels), len(gt))],
}
print(f'{"predictions":34s} {"windowed(10) = ACE reported":>28s} {"global over 400 (binary)":>26s}')
for k, p in rows.items():
    print(f'{k:34s} {windowed(p):28.3f} {q(p, gt):26.3f}')
