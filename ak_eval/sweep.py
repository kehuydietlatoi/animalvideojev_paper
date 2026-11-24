"""Offline re-decoding of saved grounding probabilities (threshold / postprocess sweep)."""
import json, sys
import numpy as np
sys.path.insert(0, '/home/dpham/Documents/donghungpham/videojev/VideoJev')
from timejev.temporal import decode, interval_iou, pair_timeline

def load(p): return [json.loads(l) for l in open(p)]

def prepare(man, pred, fps=4.):
    rows = {r['id']: r for r in load(man)}
    items, bad = [], 0
    for p in load(pred):
        r = rows[p['id']]
        pr = np.clip(np.asarray(p['probabilities'], dtype=np.float64), 1e-12, 1-1e-12)
        T = len(pr)
        frames = np.arange(2*T) / fps                      # 4-FPS grid, pairs of frames
        dur = min(r['duration'], frames[-1] + 1/fps)
        if frames[-1] >= dur: dur = frames[-1] + 1e-3
        centers, bounds = pair_timeline(frames, dur)
        items.append((np.log(pr/(1-pr)), centers, bounds, dur, r['spans'], p['interval']))
    return items

def run(items, thr, post):
    ious = np.array([interval_iou(decode(z, c, d, thr, bounds=b, postprocess=post), sp[0]) for z, c, b, d, sp, _ in items])
    return {**{f'R1@{t}': round(100*float((ious >= t).mean()), 2) for t in (.3, .5, .7)}, 'mIoU': round(100*float(ious.mean()), 2)}

if __name__ == '__main__':
    man, pred = sys.argv[1:3]
    items = prepare(man, pred)
    # sanity: reproduce saved intervals with the released decoder settings
    rep = np.mean([np.allclose(decode(z, c, d, .25, bounds=b), saved, atol=0.26) for z, c, b, d, _, saved in items])
    print('reproduced saved intervals:', round(100*rep, 1), '%')
    res = {}
    for post in ('round_repair_clamp_v1', 'none'):
        for thr in (.15, .25, .35, .5, .65, .8):
            res[f'{post}|thr={thr}'] = run(items, thr, post)
            print(post, thr, res[f'{post}|thr={thr}'])
    if len(sys.argv) > 3: json.dump(res, open(sys.argv[3], 'w'), indent=1)
