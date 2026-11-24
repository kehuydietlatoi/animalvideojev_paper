"""Shared AK action-recognition metrics (PLAN.md, Phase 1).

S: (n_clips, 140) continuous scores. Y: (n_clips, 140) 0/1 labels.
- get_map: official AK / SlowFast per-class AP, averaged over classes with >=1 positive.
- microAP: AP over all (clip, class) pairs pooled = what MSQNet's code reports as 'mAP' (torchmetrics micro).
- segment mAP: head / middle / tail (ak_official_actions.json).
- F1 (per clip, averaged): at one global threshold (tune on val, apply to test) and top-k (k=1,2).
- seen / unseen / harmonic mean for the generalized unseen-class protocol (all 140 names compete).
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

ACTS = json.load(open(Path(__file__).resolve().parent / 'manifests/ak_official_actions.json'))
SEG = np.array([a['segment'] for a in ACTS])

def get_map(S, Y, cols=None):
    if cols is not None:
        S, Y = S[:, cols], Y[:, cols]
    keep = ~np.all(Y == 0, axis=0)
    if not keep.any():
        return float('nan'), 0
    return float(np.mean(average_precision_score(Y[:, keep], S[:, keep], average=None))), int(keep.sum())

def f1_sets(P, Y):
    """Per-clip F1 between predicted 0/1 matrix P and labels Y, averaged over clips."""
    tp = (P & Y).sum(1); p = P.sum(1); g = Y.sum(1)
    prec = np.divide(tp, p, out=np.zeros(len(P)), where=p > 0)
    rec = np.divide(tp, g, out=np.zeros(len(P)), where=g > 0)
    return float(np.mean(np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(P)), where=(prec + rec) > 0)))

def f1_topk(S, Y, k):
    P = np.zeros_like(Y, bool)
    P[np.arange(len(S))[:, None], np.argsort(-S, 1)[:, :k]] = True
    return f1_sets(P, Y.astype(bool))

def f1_at(S, Y, thr):
    """Threshold F1; a clip with nothing above thr keeps its top-1 (every AK clip has >=1 label)."""
    P = S >= thr
    P[np.arange(len(S)), S.argmax(1)] = True
    return f1_sets(P, Y.astype(bool))

def tune_threshold(S, Y, n=200):
    grid = np.quantile(S, np.linspace(0.5, 0.9999, n))
    f = [f1_at(S, Y, t) for t in grid]
    i = int(np.argmax(f))
    return float(grid[i]), float(f[i])

def report(S, Y, thr=None, unseen=None):
    """thr: threshold tuned on val (None -> tune on this split, flagged). unseen: list of held-out class ids."""
    S, Y = np.asarray(S, float), np.asarray(Y).astype(int)
    r = {}
    r['mAP'], r['active_classes'] = get_map(S, Y)
    for g in ('head', 'middle', 'tail'):
        r[f'mAP_{g}'] = get_map(S, Y, SEG == g)[0]
    r['microAP'] = float(average_precision_score(Y.ravel(), S.ravel()))   # MSQNet-style 'mAP' (torchmetrics average='micro')
    r['F1_top1'], r['F1_top2'] = f1_topk(S, Y, 1), f1_topk(S, Y, 2)
    if thr is None:
        thr, _ = tune_threshold(S, Y)
        r['thr_tuned_on_this_split'] = True
    r['thr'], r['F1_thr'] = thr, f1_at(S, Y, thr)
    r['floor_random'] = get_map(np.random.default_rng(0).random(S.shape), Y)[0]
    if unseen is not None:
        u = np.zeros(S.shape[1], bool); u[list(unseen)] = True
        r['mAP_seen'], r['mAP_unseen'] = get_map(S, Y, ~u)[0], get_map(S, Y, u)[0]
        r['mAP_H'] = 2 * r['mAP_seen'] * r['mAP_unseen'] / (r['mAP_seen'] + r['mAP_unseen'])
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}

def labels_matrix(rows):
    Y = np.zeros((len(rows), len(ACTS)), int)
    for i, r in enumerate(rows):
        Y[i, r['label_ids']] = 1
    return Y

if __name__ == '__main__':     # self-check: perfect, random, constant scores
    rng = np.random.default_rng(1)
    Y = (rng.random((500, 140)) < 0.02).astype(int); Y[np.arange(500), rng.integers(0, 140, 500)] = 1
    print('perfect', report(Y + 0.0, Y, unseen=[0, 1, 2]))
    print('random ', report(rng.random(Y.shape), Y))
