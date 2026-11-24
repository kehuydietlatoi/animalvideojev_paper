"""Verify a feature cache: head(cached fp16 states) must reproduce the live logits saved during caching.
Also reports zero-shot mAP from the cached logits (order-averaged). Usage: python check_cache.py CACHE_DIR"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
import metrics

d = Path(sys.argv[1])
meta = json.load(open(d / 'meta.json'))
done = np.load(d / 'done.npy')
opts, dec, logits = (np.load(d / f'{n}.npy', mmap_mode='r') for n in ('options', 'decide', 'logits'))

repo = Path('/home/dpham/Documents/donghungpham/videojev/models/VideoJev-4B')
idx = json.load(open(repo / 'model.safetensors.index.json'))['weight_map']
W = {}
for k in ('head.q.weight', 'head.q.bias', 'head.k.weight', 'head.k.bias', 'head.bias'):
    with safe_open(repo / idx[k], 'pt') as f:
        W[k] = f.get_tensor(k).float()

def head(options, decide):                     # options [..., C, H], decide [..., H]
    k = F.normalize(F.linear(options, W['head.k.weight'], W['head.k.bias']), dim=-1, eps=1e-6)
    q = F.normalize(F.linear(decide, W['head.q.weight'], W['head.q.bias']), dim=-1, eps=1e-6)
    return torch.einsum('...cd,...d->...c', k, q) * 10.0 + W['head.bias']

ids = np.flatnonzero(done)
chk = ids[np.linspace(0, len(ids) - 1, min(200, len(ids))).astype(int)]
rec = head(torch.from_numpy(opts[chk].astype(np.float32)), torch.from_numpy(dec[chk].astype(np.float32))).numpy()
err = np.abs(rec - logits[chk])
top1 = (rec.argmax(-1) == logits[chk].argmax(-1)).mean()
print(f'{len(ids)}/{meta["n"]} clips cached, {meta["n_orders"]} order(s); checked {len(chk)}')
print(f'|head(cache) - live logits|: max {err.max():.4f}, mean {err.mean():.5f}; top-1 agreement {top1:.4f}')
man = {json.loads(l)['clip_id']: json.loads(l) for l in open(meta['manifest'])}
rows = [man[meta['clip_ids'][i]] for i in ids]
Yc = metrics.labels_matrix(rows)[:, meta.get('class_ids', list(range(140)))]
print('zero-shot from cached logits (orders averaged; mAP over the classes in this cache, head/mid/tail n/a for subsets):',
      json.dumps({k: v for k, v in (metrics.report(logits[ids].mean(1), Yc) if Yc.shape[1] == 140 else
                                    {'mAP': metrics.get_map(logits[ids].mean(1), Yc)[0]}).items()
                  if k in ('mAP', 'mAP_head', 'mAP_middle', 'mAP_tail', 'F1_top1', 'F1_top2', 'active_classes')}))
