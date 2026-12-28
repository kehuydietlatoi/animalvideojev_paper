"""Export per-clip scores of the frozen, already evaluated models, so every later re-scoring runs on CPU (review points
2, 6c, 8b, 8d). Nothing is trained or selected here, and no label is used except for the sanity check below.

Needs (workstation only): cache/{val,test}_o3, models/VideoJev-4B, runs/head/*/head.pt, runs/lora/B_r16/*_scores_o3.npy.
Writes runs/scores/{val,test}.npz (about 25 MB / 65 MB) with
  clip_ids [N] | Y [N, 140] uint8 | <model> float32: [N, 3, 140] = one score per name order, or [N, 140] for LoRA (its
  saved scores are already averaged over 3 orders).
Sanity: per-class mAP of the 3-order average must equal runs/final_test.json / the LoRA report (+-0.0002), else exit 1.

Usage: python export_scores.py            (GPU; reads ~18 GB of cache)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
import metrics

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=str(Path(__file__).resolve().parent), help='folder holding cache/ and runs/')
ap.add_argument('--no_check', action='store_true', help='debug: skip the comparison with final_test.json')
args = ap.parse_args()
ROOT = Path(args.root)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
RUNS = {'scorer': ('A_bce_e40_lr1e-3', 'A: Jev head'), 'linear': ('linear_asl_e40', 'fixed linear head'),
        'hybrid_s0': ('c_ep80', 'hybrid s0'), 'hybrid_s1': ('c_ep80_s1', 'hybrid s1'), 'hybrid_s2': ('c_ep80_s2', 'hybrid s2')}

def load_heads():
    repo = ROOT.parent / 'models/VideoJev-4B'
    idx = json.load(open(repo / 'model.safetensors.index.json'))['weight_map']
    zs = {}
    for k in ('q.weight', 'q.bias', 'k.weight', 'k.bias', 'bias'):
        with safe_open(str(repo / idx['head.' + k]), 'pt') as f:
            zs[k] = f.get_tensor('head.' + k)
    heads = {'zeroshot': zs}
    for n, (run, _) in RUNS.items():
        heads[n] = torch.load(ROOT / 'runs/head' / run / 'head.pt', map_location='cpu')
    return {n: {k: v.to(dev).float() for k, v in sd.items()} for n, sd in heads.items()}

def apply_head(sd, O, D):                     # O [b, C, H], D [b, H] -> [b, C]; same maths as final_test.py
    if 'fc.weight' in sd:
        return D @ sd['fc.weight'].T + sd['fc.bias']
    k = F.normalize(O @ sd['k.weight'].T + sd['k.bias'], dim=-1, eps=1e-6)
    q = F.normalize(D @ sd['q.weight'].T + sd['q.bias'], dim=-1, eps=1e-6)
    s = torch.einsum('bcd,bd->bc', k, q) * (sd['log_scale'].exp() if 'log_scale' in sd else 10.0) + sd['bias']
    if 'lin.weight' in sd:
        s = s + (D @ sd['lin.weight'].T + sd['lin.bias']) * sd['seen']
    return s

@torch.no_grad()
def export(split, heads):
    d = ROOT / 'cache' / f'{split}_o3'
    meta = json.load(open(d / 'meta.json'))
    man = {r['clip_id']: r for r in map(json.loads, open(meta['manifest']))}
    bad = json.load(open(d / 'bad.json')) if (d / 'bad.json').exists() else {}
    idx = np.array([i for i, c in enumerate(meta['clip_ids']) if c not in bad])
    ids = [meta['clip_ids'][i] for i in idx]
    Y = metrics.labels_matrix([man[c] for c in ids])
    O_mm, D_mm = np.load(d / 'options.npy', mmap_mode='r'), np.load(d / 'decide.npy', mmap_mode='r')
    out = {n: np.empty((len(idx), O_mm.shape[1], O_mm.shape[2]), np.float32) for n in heads}
    for a in range(0, len(idx), 128):
        O = torch.from_numpy(np.ascontiguousarray(O_mm[idx[a:a + 128]])).to(dev).float()
        D = torch.from_numpy(np.ascontiguousarray(D_mm[idx[a:a + 128]])).to(dev).float()
        for n, sd in heads.items():
            for o in range(O.shape[1]):
                out[n][a:a + 128, o] = apply_head(sd, O[:, o], D[:, o]).cpu().numpy()
        if a % 1280 == 0:
            print(f'{split} {a}/{len(idx)}', flush=True)
    lp = ROOT / f'runs/lora/B_r16/{split}_scores_o3.npy'
    if lp.exists():
        L = np.load(lp).astype(np.float32)
        assert len(L) == len(meta['clip_ids']), (L.shape, len(meta['clip_ids']))
        out['lora'] = L[idx]
    else:
        print('NOTE: no', lp, '-> LoRA left out')
    return ids, Y, out

def check(split, Y, out):
    ref = json.load(open(ROOT / 'runs/final_test.json'))['rows']
    want = {'zeroshot': ref['zero-shot VideoJev head'][split]['mAP']}
    want.update({n: ref[k][split]['mAP'] for n, (_, k) in RUNS.items()})
    if 'lora' in out:
        want['lora'] = json.load(open(ROOT / f'runs/lora/B_r16/{split}_o3.json'))['report']['mAP']
    ok = True
    for n, w in want.items():
        m = metrics.get_map(out[n].mean(1) if out[n].ndim == 3 else out[n], Y)[0]
        good = abs(m - w) <= 2e-4
        ok &= good
        print(f'{split:5s}{n:10s} mAP {m:.4f}  saved {w:.4f}  {"ok" if good else "MISMATCH"}')
    return ok

heads = load_heads()
(ROOT / 'runs/scores').mkdir(parents=True, exist_ok=True)
ok = True
for split in ('val', 'test'):
    ids, Y, out = export(split, heads)
    p = ROOT / 'runs/scores' / f'{split}.npz'
    np.savez_compressed(p, clip_ids=np.array(ids), Y=Y.astype(np.uint8), **out)
    print('wrote', p, f'{p.stat().st_size / 1e6:.0f} MB')
    if not args.no_check:
        ok &= check(split, Y, out)
sys.exit(0 if ok else 1)
