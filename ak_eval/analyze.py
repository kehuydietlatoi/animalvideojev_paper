"""Breakdown of VideoJev predictions on AnimalKingdom (grounding + action MCQ)."""
import json, sys
from collections import defaultdict
import numpy as np

def load(p): return [json.loads(l) for l in open(p)]
def iou(a, b):
    inter = max(0., min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter/union if union > 0 else 0.

def grounding(man, pred):
    rows = {r['id']: r for r in load(man)}
    preds = load(pred)
    ious, rel, plen, glen, empty = [], [], [], [], 0
    for p in preds:
        r = rows[p['id']]
        g = r['spans'][0]; it = p['interval']
        if it is None or it[1] <= it[0]: empty += 1
        ious.append(iou(it, g) if it else 0.)
        rel.append((g[1]-g[0])/r['duration'])
        plen.append((it[1]-it[0]) if it else 0); glen.append(g[1]-g[0])
    ious, rel = np.array(ious), np.array(rel)
    out = {f'R1@{t}': round(100*float((ious >= t).mean()), 2) for t in (.1, .3, .5, .7)}
    out['mIoU'] = round(100*float(ious.mean()), 2); out['n'] = len(ious); out['empty_preds'] = empty
    out['mean_pred_len_s'] = round(float(np.mean(plen)), 2); out['mean_gt_len_s'] = round(float(np.mean(glen)), 2)
    bins = [(0, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 1.01)]
    out['by_gt_fraction_of_video'] = {f'{a:.2f}-{min(b,1):.2f}': dict(n=int(m.sum()), mIoU=round(100*float(ious[m].mean()), 2),
        R1_05=round(100*float((ious[m] >= .5).mean()), 2)) for a, b in bins if (m := (rel >= a) & (rel < b)).sum()}
    return out

def choice(man, pred):
    rows = {r['id']: r for r in load(man)}
    preds = load(pred)
    ok = [p['answer_index'] == rows[p['id']]['answer_index'] for p in preds]
    # "lenient": predicted option is any of the clip's GT labels (multi-label clips)
    len_ok = [rows[p['id']]['options'][p['answer_index']][3:-1] in rows[p['id']]['gt_labels'] for p in preds]
    per = defaultdict(list)
    for p, o in zip(preds, ok):
        r = rows[p['id']]; per[r['options'][r['answer_index']][3:-1]].append(o)
    worst = sorted(((k, len(v), np.mean(v)) for k, v in per.items() if len(v) >= 8), key=lambda x: x[2])
    return dict(n=len(ok), accuracy=round(100*np.mean(ok), 2), any_gt_label_accuracy=round(100*np.mean(len_ok), 2), chance=20.0,
                hardest_actions=[(k, n, round(100*a, 1)) for k, n, a in worst[:6]],
                easiest_actions=[(k, n, round(100*a, 1)) for k, n, a in worst[-6:]])

if __name__ == '__main__':
    kind, man, pred = sys.argv[1:4]
    print(json.dumps((grounding if kind == 'g' else choice)(man, pred), indent=1))
