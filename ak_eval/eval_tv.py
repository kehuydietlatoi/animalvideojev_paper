"""Step 28 evaluation: does the test-like val predict test? All numbers with ONE name order (order 0), because the
tv_* vals have one order. Heads: tv_{testlike,random}_{linear,hyb} (trained on the step-28 splits) and the original
c_ep80 / linear_asl_e40 (old val, order 0 only). Prints val mAP vs test mAP and the gap. -> runs/tv_eval.json"""
import json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import average_precision_score
import metrics
HERE = Path(__file__).resolve().parent; dev = 'cuda'

def cache(s, order=0):
    d = HERE / 'cache' / s; m = json.load(open(d / 'meta.json'))
    man = {json.loads(l)['clip_id']: json.loads(l) for l in open(m['manifest'])}
    O = torch.from_numpy(np.ascontiguousarray(np.load(d / 'options.npy', mmap_mode='r')[:, order])).to(dev)
    D = torch.from_numpy(np.ascontiguousarray(np.load(d / 'decide.npy', mmap_mode='r')[:, order])).to(dev)
    return O, D, metrics.labels_matrix([man[c] for c in m['clip_ids']])

@torch.no_grad()
def score(sd, O, D):
    sd = {k: v.to(dev).float() for k, v in sd.items()}; out = []
    for i in range(0, len(O), 256):
        d, o = D[i:i+256].float(), O[i:i+256].float()
        if 'fc.weight' in sd:
            s = d @ sd['fc.weight'].T + sd['fc.bias']
        else:
            k = F.normalize(o @ sd['k.weight'].T + sd['k.bias'], dim=-1, eps=1e-6)
            q = F.normalize(d @ sd['q.weight'].T + sd['q.bias'], dim=-1, eps=1e-6)
            s = torch.einsum('bcd,bd->bc', k, q) * sd['log_scale'].exp() + sd['bias'] + (d @ sd['lin.weight'].T + sd['lin.bias']) * sd['seen']
        out.append(s.cpu())
    return torch.cat(out).numpy()

Ot, Dt, Yt = cache('test_o3'); Ov, Dv, Yv = cache('val_o3')
res = {}
for run in ('tv_testlike_linear', 'tv_testlike_hyb', 'tv_random_linear', 'tv_random_hyb', 'linear_asl_e40', 'c_ep80'):
    sd = torch.load(HERE / 'runs/head' / run / 'head.pt', map_location='cpu')
    m = json.load(open(HERE / 'runs/head' / run / 'metrics.json'))
    if run.startswith('tv_'):
        val_map, val_micro = m['best_val']['mAP'], m['best_val']['microAP']
    else:
        Sv = score(sd, Ov, Dv); val_map, val_micro = metrics.get_map(Sv, Yv)[0], average_precision_score(Yv.ravel(), Sv.ravel())
    St = score(sd, Ot, Dt)
    t_map, t_micro = metrics.get_map(St, Yt)[0], average_precision_score(Yt.ravel(), St.ravel())
    res[run] = dict(val_mAP=round(val_map, 4), test_mAP=round(t_map, 4), gap=round(val_map - t_map, 4),
                    val_micro=round(float(val_micro), 4), test_micro=round(float(t_micro), 4), gap_micro=round(float(val_micro - t_micro), 4))
    print(f'{run:22s} val {val_map*100:5.1f}  test {t_map*100:5.1f}  gap {100*(val_map-t_map):+5.1f}   | micro val {val_micro*100:5.1f} test {t_micro*100:5.1f} gap {100*(val_micro-t_micro):+5.1f}', flush=True)
json.dump(res, open(HERE / 'runs/tv_eval.json', 'w'), indent=1)
