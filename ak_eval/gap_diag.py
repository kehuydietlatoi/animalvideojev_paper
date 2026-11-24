"""Step 27: why does val overestimate the trained heads on test by ~13 per-class mAP (zero-shot unchanged)?

Diagnostics (no training of the main heads, no test-driven change to any model):
 1. Species overlap (AK AR_metadata.xlsx list_animal): share of val / test clips whose species all occur in train;
    hybrid / zero-shot mAP split by 'species seen in train' vs not.
 2. k-NN label transfer from train (standardised <|decide|> states, cosine, k=10): if val shares scenes / source
    videos with train, k-NN mAP is much higher on val than on test.
 3. Domain probe: logistic regression separating train clips from val clips vs train clips from test clips
    (held-out AUC). AUC≈0.5 for val but >0.5 for test = test is a shifted distribution.
 4. Hybrid score vs number of train clips of the same species (binned).
Usage: python gap_diag.py -> prints, writes runs/gap_diag.json
"""
import ast, json, collections
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import metrics

HERE = Path(__file__).resolve().parent
dev = 'cuda'
AR = json.load(open(HERE / 'manifests/ak_ar_metadata.json'))

def split(s):
    m = json.load(open(HERE / 'cache' / s / 'meta.json'))
    man = {json.loads(l)['clip_id']: json.loads(l) for l in open(m['manifest'])}
    bad = json.load(open(HERE / 'cache' / s / 'bad.json')) if (HERE / 'cache' / s / 'bad.json').exists() else {}
    ids = m['clip_ids']
    keep = np.array([c not in bad for c in ids])
    D = torch.from_numpy(np.load(HERE / 'cache' / s / 'decide.npy', mmap_mode='r')[:, 0].astype(np.float32))
    L = np.load(HERE / 'cache' / s / 'logits.npy').mean(1)
    Y = metrics.labels_matrix([man[c] for c in ids])
    return [c for c, k in zip(ids, keep) if k], D[keep], L[keep], Y[keep]

tr_ids, Dtr, _, Ytr = split('train_o1')
va_ids, Dva, Lva, Yva = split('val_o3')
te_ids, Dte, Lte, Yte = split('test_o3')
Hva = np.mean([np.load(HERE / 'runs/head' / r / 'val_scores.npy') for r in ('c_ep80', 'c_ep80_s1', 'c_ep80_s2')], 0)
Hte = np.load(HERE / 'runs/final_test_scores_hybrid_ens.npy')
assert len(Hva) == len(va_ids) and len(Hte) == len(te_ids)
res = {}

# 1. species overlap -----------------------------------------------------------------------------------------
def species(c):
    try:
        return frozenset(s.strip().lower() for s in ast.literal_eval(AR[c]['animals']))
    except Exception:
        return frozenset()
train_sp = collections.Counter(s for c in tr_ids for s in species(c))
def seen(c):
    sp = species(c)
    return bool(sp) and all(train_sp[s] > 0 for s in sp)
out = {}
for name, ids, H, L, Y in (('val', va_ids, Hva, Lva, Yva), ('test', te_ids, Hte, Lte, Yte)):
    m = np.array([seen(c) for c in ids])
    nmin = np.array([min([train_sp[s] for s in species(c)] or [0]) for c in ids])
    r = dict(frac_species_seen=round(float(m.mean()), 4), n=len(ids),
             median_train_clips_same_species=float(np.median(nmin)))
    for part, mm in (('species_seen', m), ('species_unseen', ~m)):
        if mm.sum() > 20:
            r[part] = dict(n=int(mm.sum()), hybrid_mAP=round(metrics.get_map(H[mm], Y[mm])[0], 4),
                           zeroshot_mAP=round(metrics.get_map(L[mm], Y[mm])[0], 4),
                           hybrid_top1F1=round(metrics.f1_topk(H[mm], Y[mm], 1), 4))
    bins = {}
    for lo, hi in ((0, 1), (1, 10), (10, 50), (50, 200), (200, 10**9)):
        mm = (nmin >= lo) & (nmin < hi)
        if mm.sum() > 20:
            bins[f'[{lo},{hi})'] = dict(n=int(mm.sum()), hybrid_top1F1=round(metrics.f1_topk(H[mm], Y[mm], 1), 4),
                                        zeroshot_top1F1=round(metrics.f1_topk(L[mm], Y[mm], 1), 4))
    r['by_train_clips_same_species'] = bins
    out[name] = r
res['species'] = out
print('1. species:', json.dumps(out, indent=1), flush=True)

# 2. k-NN label transfer ------------------------------------------------------------------------------------
mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-3
Z = lambda D: F.normalize(((D - mu) / sd).to(dev), dim=-1)
Ztr, Yt_g = Z(Dtr), torch.from_numpy(Ytr).float().to(dev)
def knn(D, k=10):
    S = []
    Zx = Z(D)
    for i in range(0, len(Zx), 1024):
        sim = Zx[i:i + 1024] @ Ztr.T
        v, j = sim.topk(k, dim=1)
        w = torch.softmax(v / 0.05, dim=1)
        S.append((w[:, :, None] * Yt_g[j]).sum(1).cpu())
    return torch.cat(S).numpy()
Kva, Kte = knn(Dva), knn(Dte)
res['knn'] = dict(val=metrics.report(Kva, Yva, thr=0.5), test=metrics.report(Kte, Yte, thr=0.5))
print('2. kNN (k=10) per-class mAP / micro: val %.1f / %.1f   test %.1f / %.1f' % (
    res['knn']['val']['mAP'] * 100, res['knn']['val']['microAP'] * 100,
    res['knn']['test']['mAP'] * 100, res['knn']['test']['microAP'] * 100), flush=True)

# 3. domain probe -------------------------------------------------------------------------------------------
def probe(Dx, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = min(len(Dx), 2400)
    a = Dtr[torch.randperm(len(Dtr), generator=g)[:n]]
    b = Dx[torch.randperm(len(Dx), generator=g)[:n]]
    X = torch.cat([a, b]); y = torch.cat([torch.zeros(n), torch.ones(n)])
    X = ((X - mu) / sd).to(dev); y = y.to(dev)
    p = torch.randperm(2 * n, generator=g).to(dev); X, y = X[p], y[p]
    cut = int(1.5 * n)
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True); b0 = torch.zeros((), device=dev, requires_grad=True)
    opt = torch.optim.Adam([w, b0], lr=1e-2)
    for _ in range(300):
        loss = F.binary_cross_entropy_with_logits(X[:cut] @ w + b0, y[:cut]) + 1e-3 * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float(roc_auc_score(y[cut:].cpu().numpy(), (X[cut:] @ w + b0).cpu().numpy()))
res['domain_auc'] = dict(train_vs_val=[round(probe(Dva, s), 4) for s in range(3)],
                         train_vs_test=[round(probe(Dte, s), 4) for s in range(3)])
print('3. domain probe AUC (3 seeds):', res['domain_auc'], flush=True)

# label statistics -------------------------------------------------------------------------------------------
res['labels'] = {n: dict(labels_per_clip=round(float(Y.sum(1).mean()), 3), active_classes=int((Y.sum(0) > 0).sum()))
                 for n, Y in (('train', Ytr), ('val', Yva), ('test', Yte))}
print('labels:', res['labels'])
json.dump(res, open(HERE / 'runs/gap_diag.json', 'w'), indent=1)
