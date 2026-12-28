"""CPU re-scoring of the exported test scores (review points 2, 8b, 8d). Run export_scores.py first; without it only the
generative baseline (runs/gen_test/scores.jsonl, in the repo) is scored.

1. MSQNet scheme, as in its released code (github.com/mondalanindya/MSQNet, a340f6e of 2023-10 and 645ce78 of 2026-10):
   torchmetrics MultilabelAveragePrecision(average='micro') on each test batch, then the mean over batches weighted by
   batch size. Default batch size 32 in 2023, 16 in 2026. The result depends on batch size and on which clips share a
   batch, so we report several sizes in file order plus random groupings.
2. Paired clip bootstrap (1,000): 95% intervals for per-class mAP, tail mAP and pooled micro-AP, and for differences.
   Classes without positives in a resample are dropped, as in metrics.get_map.

Usage: python rescore.py [--boot 1000] [--workers N]   -> runs/rescore.json
       python rescore.py --selftest                    compares with sklearn and (if installed) torchmetrics
"""
import argparse, json, os, sys, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')                          # one thread per worker process
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import metrics

HERE = Path(__file__).resolve().parent
TAIL = metrics.SEG == 'tail'
BATCH_SIZES = (8, 16, 32, 64)

class AP:
    """Average precision of every column under per-clip weights. Sorted once; a resample then needs one cumulative sum
    and lookups at the positives only. Equals sklearn.average_precision_score, ties included (precision is read at the
    end of each tied group)."""
    def __init__(self, S, Y, rows=None):                   # S, Y [n, c]; rows = clip index of each row
        n, c = S.shape
        o = np.argsort(-S, axis=0, kind='stable')
        s, y = np.take_along_axis(S, o, 0), np.take_along_axis(Y, o, 0).T.ravel() > 0
        last = np.ones((n, c), bool); last[:-1] = s[1:] != s[:-1]
        end = np.minimum.accumulate(np.where(last, np.arange(n)[:, None], n)[::-1], axis=0)[::-1]
        end = (end + np.arange(c) * n).T.ravel()           # flat position (column by column) where the tied group ends
        self.c, self.rows = c, (o if rows is None else rows[o]).T.ravel()
        pos = np.flatnonzero(y)
        self.col, self.prow, self.end = pos // n, self.rows[pos], end[pos]
        self.start = self.col * n                          # first flat position of the column
        self.ntp = np.cumsum(y)[self.end]                  # positives (all columns) up to the group end
        self.ntp0 = np.concatenate([[0], np.cumsum(np.bincount(self.col, minlength=c))])[self.col]
    def __call__(self, w):                                 # w: integer weight (resample count) per clip
        w = np.asarray(w, np.int64)
        tot = np.concatenate([[0], np.cumsum(w[self.rows])])
        wp = w[self.prow]
        tp = np.concatenate([[0], np.cumsum(wp)])
        t = tp[self.ntp] - tp[self.ntp0]
        prec = np.divide(t, tot[self.end + 1] - tot[self.start], out=np.zeros(len(t)), where=t > 0)
        pos = np.bincount(self.col, wp, self.c)
        return np.divide(np.bincount(self.col, wp * prec, self.c), pos, out=np.full(self.c, np.nan), where=pos > 0)

def micro(S, Y):
    return float(AP(S.reshape(-1, 1), Y.reshape(-1, 1))(np.ones(S.size, int))[0])

def msqnet(S, Y, bs, order=None):
    """Size-weighted mean of per-batch micro-AP. torchmetrics applies a float32 sigmoid when a batch has values outside
    [0, 1]; kept, because saturation can create ties."""
    if order is not None:
        S, Y = S[order], Y[order]
    tot = 0.0
    for a in range(0, len(S), bs):
        s, y = S[a:a + bs].astype(np.float32), Y[a:a + bs]
        if s.min() < 0 or s.max() > 1:
            with np.errstate(over='ignore'):
                s = np.float32(1) / (np.float32(1) + np.exp(-s))
        tot += micro(s, y) * len(s)
    return tot / len(S)

def stats(S, Y, B):
    """[1 + n_boot, 3]: per-class mAP, tail mAP, pooled micro-AP; row 0 = the full test set."""
    n, c = S.shape
    per, mic = AP(S, Y), AP(S.reshape(-1, 1), Y.reshape(-1, 1), np.repeat(np.arange(n), c))
    out = []
    for w in [np.ones(n, int)] + [np.bincount(b, minlength=n) for b in B]:
        a = per(w)
        out.append((np.nanmean(a), np.nanmean(a[TAIL]), mic(w)[0]))
    return np.array(out)

def job(a):
    name, S, Y, boot = a
    t = time.time()
    n = len(S)
    B = np.random.default_rng(0).integers(0, n, (boot, n))  # same resamples for every model -> paired
    r = {'msqnet_file_order': {str(b): msqnet(S, Y, b) for b in BATCH_SIZES}}
    rng = np.random.default_rng(1)
    sh = [msqnet(S, Y, 32, rng.permutation(n)) for _ in range(10)]
    r['msqnet_bs32_random_groups'] = dict(mean=float(np.mean(sh)), min=float(min(sh)), max=float(max(sh)))
    return name, r, stats(S, Y, B), time.time() - t

def load():
    man = [json.loads(l) for l in open(HERE / 'manifests/phase1/test.jsonl')]
    ids, Y = [r['clip_id'] for r in man], metrics.labels_matrix(man)
    M = {}
    g = {r['clip_id']: r['sum'] for r in map(json.loads, open(HERE / 'runs/gen_test/scores.jsonl'))}
    M['generative_1order'] = np.array([g[c] for c in ids], float)
    p = HERE / 'runs/scores/test.npz'
    if p.exists():
        z = np.load(p)
        assert z['clip_ids'].tolist() == ids and (z['Y'] == Y).all(), 'exported clips differ from the manifest'
        for k in z.files:
            if k not in ('clip_ids', 'Y'):
                M[k] = (z[k].mean(1) if z[k].ndim == 3 else z[k]).astype(float)
        M['zeroshot_1order'] = z['zeroshot'][:, 0].astype(float)
    else:
        print('NOTE: runs/scores/test.npz missing -> generative baseline only')
    return M, Y

PAIRS = [('zeroshot_1order', 'generative_1order'), ('hybrid_s0', 'linear'), ('hybrid_s0', 'zeroshot'), ('lora', 'hybrid_s0')]

def main(boot, workers):
    M, Y = load()
    res, st = {}, {}
    with Pool(min(workers, len(M))) as pool:
        for name, r, s, dt in pool.imap_unordered(job, [(n, S, Y, boot) for n, S in M.items()]):
            res[name], st[name] = r, s
            print(f'{name} done in {dt:.0f}s', flush=True)
    keys = ('mAP', 'mAP_tail', 'microAP')
    ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    for n in M:
        assert abs(st[n][0, 0] - metrics.get_map(M[n], Y)[0]) < 1e-9, n
        res[n].update({k: dict(value=float(st[n][0, i]), ci95=ci(st[n][1:, i]), boot_mean=float(st[n][1:, i].mean())) for i, k in enumerate(keys)})
    diff = {f'{a} - {b}': {k: dict(value=float(st[a][0, i] - st[b][0, i]), ci95=ci(st[a][1:, i] - st[b][1:, i]))
                           for i, k in enumerate(keys)} for a, b in PAIRS if a in M and b in M}
    json.dump(dict(n_test=len(Y), boot=boot, models=res, differences=diff), open(HERE / 'runs/rescore.json', 'w'), indent=1)
    f = lambda d: f"{100*d['value']:5.1f} [{100*d['ci95'][0]:.1f}, {100*d['ci95'][1]:.1f}]"
    print(f'\n{"model":19s}{"per-class mAP":>20s}{"tail mAP":>20s}{"micro-AP pooled":>20s}   MSQNet scheme, batch ' + ' / '.join(map(str, BATCH_SIZES)) + '   (32, random groups)')
    for n in M:
        r = res[n]; g = r['msqnet_bs32_random_groups']
        print(f'{n:19s}' + ''.join(f'{f(r[k]):>20s}' for k in keys) + '   ' + ' / '.join(f'{100*v:.1f}' for v in r['msqnet_file_order'].values())
              + f"   ({100*g['min']:.1f}-{100*g['max']:.1f})")
    for n, d in diff.items():
        print(f'{n}: ' + ', '.join(f'{k} {f(d[k])}' for k in keys))

def selftest():
    from sklearn.metrics import average_precision_score as sk
    rng = np.random.default_rng(0)
    n = 200
    Y = (rng.random((n, 140)) < 0.03).astype(int); Y[np.arange(n), rng.integers(0, 140, n)] = 1
    for nm, S in {'continuous': rng.normal(size=Y.shape) * 5 + 3 * Y, 'many ties': np.round(rng.normal(size=Y.shape) + Y, 1)}.items():
        assert abs(micro(S, Y) - sk(Y.ravel(), S.ravel())) < 1e-12
        b = rng.integers(0, n, n); s = stats(S, Y, [b])
        assert abs(s[1, 0] - metrics.get_map(S[b], Y[b])[0]) < 1e-12
        assert abs(s[1, 1] - metrics.get_map(S[b], Y[b], TAIL)[0]) < 1e-12
        assert abs(s[1, 2] - sk(Y[b].ravel(), S[b].ravel())) < 1e-12
        try:
            import torch
            from torchmetrics.classification import MultilabelAveragePrecision
        except ImportError:
            print('torchmetrics not installed: MSQNet scheme not compared'); continue
        m = MultilabelAveragePrecision(num_labels=140, average='micro')
        for bs in (16, 32):                                # the loop of MSQNet's test(), last batch smaller
            tot = 0.0
            for a in range(0, n, bs):
                o, l = torch.tensor(S[a:a + bs], dtype=torch.float32), torch.tensor(Y[a:a + bs]).long()
                tot += m(o, l).item() * len(o)
            d = abs(tot / n - msqnet(S, Y, bs))
            assert d < 1e-5, (nm, bs, d)
            print(f'{nm}, batch {bs}: MSQNet loop {tot/n:.6f} = ours (diff {d:.1e})')
    print('selftest ok')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit()
    t = time.time(); main(a.boot, a.workers); print(f'{time.time()-t:.0f}s')
