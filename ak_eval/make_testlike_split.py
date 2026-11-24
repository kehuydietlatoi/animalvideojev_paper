"""Step 28: a test-like validation split by adversarial validation (uses unlabelled TEST inputs only, never test labels).

Pool = all official-train clips we have cached: train_o1 (21,586) + val_o3 order 0 (2,417) = 24,003 clips.
A logistic-regression probe separates pool clips from test clips on standardised <|decide|> states (order 0);
5-fold cross-fitting so every pool clip is scored by a probe that never saw it. The ~10% most test-like pool clips
become the new val ('testlike'); a random 10% of the pool is the control ('random'). Everything else is train.
Usage: python make_testlike_split.py -> manifests/phase1/tv_testlike.json, tv_random.json (+ summary printed)
"""
import json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import metrics

HERE = Path(__file__).resolve().parent
dev = 'cuda'
FRAC, SEED = 0.10, 0

def dec(s):
    d = HERE / 'cache' / s
    m = json.load(open(d / 'meta.json'))
    done = np.load(d / 'done.npy')
    bad = json.load(open(d / 'bad.json')) if (d / 'bad.json').exists() else {}
    idx = [i for i, c in enumerate(m['clip_ids']) if done[i] and c not in bad]
    man = {json.loads(l)['clip_id']: json.loads(l) for l in open(m['manifest'])}
    D = torch.from_numpy(np.load(d / 'decide.npy', mmap_mode='r')[idx, 0].astype(np.float32))
    return [m['clip_ids'][i] for i in idx], D, metrics.labels_matrix([man[m['clip_ids'][i]] for i in idx])

ids_a, Da, Ya = dec('train_o1')
ids_b, Db, Yb = dec('val_o3')
_, Dt, _ = dec('test_o3')
pool_ids, Dp, Yp = ids_a + ids_b, torch.cat([Da, Db]), np.concatenate([Ya, Yb])
src = ['train_o1'] * len(ids_a) + ['val_o3'] * len(ids_b)
mu, sd = Dp.mean(0), Dp.std(0) + 1e-3
Zp, Zt = ((Dp - mu) / sd).to(dev), ((Dt - mu) / sd).to(dev)

def fit(X, y, steps=400):
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True); b = torch.zeros((), device=dev, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    pw = (1 - y).sum() / y.sum()                                  # balance pool vs test
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y, pos_weight=pw) + 1e-3 * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(), b.detach()

rng = np.random.default_rng(SEED)
fp, ft = rng.integers(0, 5, len(Zp)), rng.integers(0, 5, len(Zt))
score_p, score_t = np.zeros(len(Zp)), np.zeros(len(Zt))
for k in range(5):
    tr_p, tr_t = torch.from_numpy(fp != k).to(dev), torch.from_numpy(ft != k).to(dev)
    X = torch.cat([Zp[tr_p], Zt[tr_t]]); y = torch.cat([torch.zeros(int(tr_p.sum()), device=dev), torch.ones(int(tr_t.sum()), device=dev)])
    w, b = fit(X, y)
    with torch.no_grad():
        score_p[fp == k] = (Zp[torch.from_numpy(fp == k).to(dev)] @ w + b).cpu().numpy()
        score_t[ft == k] = (Zt[torch.from_numpy(ft == k).to(dev)] @ w + b).cpu().numpy()
auc = roc_auc_score(np.r_[np.zeros(len(score_p)), np.ones(len(score_t))], np.r_[score_p, score_t])
n_val = int(round(FRAC * len(pool_ids)))
sel_t = np.argsort(-score_p)[:n_val]
sel_r = rng.permutation(len(pool_ids))[:n_val]
summary = dict(pool=len(pool_ids), n_val=n_val, cross_fitted_auc_pool_vs_test=round(float(auc), 4))
for name, sel in (('testlike', sel_t), ('random', sel_r)):
    m = np.zeros(len(pool_ids), bool); m[sel] = True
    Yv = Yp[m]
    summary[name] = dict(active_classes=int((Yv.sum(0) > 0).sum()), labels_per_clip=round(float(Yv.sum(1).mean()), 3),
                         from_old_val=int(sum(src[i] == 'val_o3' for i in sel)),
                         mean_testlike_score=round(float(score_p[m].mean()), 3),
                         classes_lost_from_train=int(((Yp[~m].sum(0) == 0) & (Yp.sum(0) > 0)).sum()))
    json.dump(dict(val=[pool_ids[i] for i in sorted(sel)], pool_sources=['cache/train_o1', 'cache/val_o3'],
                   method=name, frac=FRAC, seed=SEED, auc=summary['cross_fitted_auc_pool_vs_test']),
              open(HERE / 'manifests/phase1' / f'tv_{name}.json', 'w'))
summary['test_mean_score'] = round(float(score_t.mean()), 3)
summary['pool_mean_score'] = round(float(score_p.mean()), 3)
print(json.dumps(summary, indent=1))
json.dump(summary, open(HERE / 'manifests/phase1/tv_summary.json', 'w'), indent=1)
