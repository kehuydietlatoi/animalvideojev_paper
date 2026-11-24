"""Step 30: LoRA B vs hybrid (seed 0 = LoRA's starting head) on the official test, 3 orders each.
Point metrics (metrics.report, F1 threshold tuned on val and applied to test) + paired clip bootstrap
(1,000 for per-class mAP and tail mAP, 200 for micro-AP: slower). -> runs/lora/B_r16/test_compare.json
"""
import json, numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import average_precision_score
import metrics

def hyb(split):
    sd = torch.load('runs/head/c_ep80/head.pt', map_location='cuda')
    m = json.load(open(f'cache/{split}_o3/meta.json'))
    man = {json.loads(l)['clip_id']: json.loads(l) for l in open(m['manifest'])}
    Y = metrics.labels_matrix([man[c] for c in m['clip_ids']])
    O = np.load(f'cache/{split}_o3/options.npy', mmap_mode='r'); D = np.load(f'cache/{split}_o3/decide.npy', mmap_mode='r'); S = []
    with torch.no_grad():
        for i in range(0, len(Y), 256):
            o = torch.from_numpy(np.array(O[i:i+256])).cuda().float(); d = torch.from_numpy(np.array(D[i:i+256])).cuda().float()
            k = F.normalize(o @ sd['k.weight'].T + sd['k.bias'], dim=-1, eps=1e-6); q = F.normalize(d @ sd['q.weight'].T + sd['q.bias'], dim=-1, eps=1e-6)
            S.append((torch.einsum('bocd,bod->boc', k, q) * 10 + sd['bias'] + d @ sd['lin.weight'].T + sd['lin.bias']).mean(1).cpu().numpy())
    return np.concatenate(S), Y, m['clip_ids']

Ht, Yt, ids = hyb('test'); Hv, Yv, _ = hyb('val')
assert [json.loads(l)['clip_id'] for l in open('manifests/phase1/test.jsonl')] == ids
Lt = np.load('runs/lora/B_r16/test_scores_o3.npy'); Lv = np.load('runs/lora/B_r16/val_scores_o3.npy')
out = {}
for n, (sv, st) in {'hybrid_s0': (Hv, Ht), 'lora_B': (Lv, Lt)}.items():
    thr, _ = metrics.tune_threshold(sv, Yv)
    r = metrics.report(st, Yt, thr=thr)
    out[n] = {k: r[k] for k in ('mAP', 'mAP_head', 'mAP_middle', 'mAP_tail', 'microAP', 'F1_top1', 'F1_top2', 'F1_thr')}
    out[n]['val_mAP'] = metrics.get_map(sv, Yv)[0]; out[n]['thr_from_val'] = float(thr)
    print(n, {k: round(v * 100, 2) for k, v in out[n].items() if k != 'thr_from_val'}, flush=True)
acts = json.load(open('manifests/ak_official_actions.json'))
tail = [i for i, a in enumerate(acts) if a.get('segment') == 'tail']
rng = np.random.default_rng(0); B = {'mAP': [], 'mAP_tail': [], 'microAP': []}
for b in range(1000):
    i = rng.integers(0, len(Yt), len(Yt))
    B['mAP'].append(metrics.get_map(Lt[i], Yt[i])[0] - metrics.get_map(Ht[i], Yt[i])[0])
    if tail: B['mAP_tail'].append(metrics.get_map(Lt[i], Yt[i], tail)[0] - metrics.get_map(Ht[i], Yt[i], tail)[0])
    if b < 200:
        B['microAP'].append(average_precision_score(Yt[i].ravel(), Lt[i].ravel()) - average_precision_score(Yt[i].ravel(), Ht[i].ravel()))
    if (b + 1) % 100 == 0: print('boot', b + 1, flush=True)
bs = {k: dict(n=len(v), mean=float(np.mean(v)), ci95=np.percentile(v, [2.5, 97.5]).tolist()) for k, v in B.items() if v}
print('LoRA B - hybrid s0:', {k: f"{v['mean']*100:+.2f} [{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}] (n={v['n']})" for k, v in bs.items()}, flush=True)
json.dump(dict(test=out, bootstrap_lora_minus_hybrid_s0=bs, n_test=len(Yt)), open('runs/lora/B_r16/test_compare.json', 'w'), indent=1)
