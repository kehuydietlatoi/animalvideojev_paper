"""Phase 1: zero-shot VideoJev-4B on the frozen val split (manifests/phase1/val.jsonl).

Per clip: fps in FPS x 2 candidate orders (canonical index order, and one fixed random permutation, seed 0).
Video features are encoded once per fps and reused for both orders. Logits are stored in canonical class order.
Purpose: (1) redo the fps choice on val instead of test; (2) measure candidate-order sensitivity -> caching decision.
Raw AK names, question only. Resumable. Usage: python zs_val.py [SPLIT=val] [START N]
"""
import json, sys, time
from pathlib import Path
import av, numpy as np, torch
from transformers import AutoModel, AutoProcessor

HERE = Path(__file__).resolve().parent
VID = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition/video-002/video')
split = sys.argv[1] if len(sys.argv) > 1 else 'val'
rows = [json.loads(l) for l in open(HERE / 'manifests/phase1' / f'{split}.jsonl')]
if len(sys.argv) > 3:
    rows = rows[int(sys.argv[2]):int(sys.argv[2]) + int(sys.argv[3])]
FPS = (2.0, 4.0, 8.0)
acts = json.load(open(HERE / 'manifests/ak_official_actions.json'))
names = [a['action'].strip().rstrip('.') + '.' for a in acts]        # raw AK names (same format as step 11)
perm = np.random.default_rng(0).permutation(len(names))               # order B: position j shows class perm[j]
ORDERS = {'A': np.arange(len(names)), 'B': perm}
QUESTION = 'Which action is the animal performing in this video?'
out = HERE / 'runs' / f'phase1_zs_{split}'; out.mkdir(parents=True, exist_ok=True)

repo = '/home/dpham/Documents/donghungpham/videojev/models/VideoJev-4B'
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16,
                                  device_map={'': 'cuda:0'}, attn_implementation='flash_attention_2')
model.prepare_for_inference()
mod = sys.modules[type(model).__module__]
CTX = 262144

log = out / 'scores.jsonl'
done = {json.loads(l)['clip_id'] for l in open(log)} if log.exists() else set()
t0, k = time.time(), 0
with open(log, 'a') as f, torch.inference_mode():
    for r in rows:
        if r['clip_id'] in done:
            continue
        path = str(VID / f"{r['clip_id']}.mp4")
        with av.open(path) as c:
            s = c.streams.video[0]
            dur = float(s.duration * s.time_base) if s.duration is not None else c.duration / 1e6
        rec = dict(clip_id=r['clip_id'], label_ids=r['label_ids'], family=r['family'], duration=round(dur, 3))
        for fps in FPS:
            pixels, record = mod.prepare_video(proc, path, fps=fps, max_frames=2048, context=CTX)
            feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
            rec[f'steps_{fps:g}'] = record['grid_thw'][0]
            for oname, order in ORDERS.items():
                q = [{'id': r['clip_id'], 'task': 'choice', 'query': QUESTION, 'options': [names[i] for i in order]}]
                (batch, _), = list(mod.prepare_query_groups(proc, record, q, CTX))
                o = model(**batch, visual_features=feats)
                n = int(o.score_mask[0].sum()); assert n == len(names)
                lg = np.empty(len(names)); lg[order] = o.logits[0, :n].float().cpu().numpy()
                rec[f'logits_{fps:g}_{oname}'] = [round(float(x), 4) for x in lg]
        f.write(json.dumps(rec) + '\n'); f.flush(); k += 1
        if k % 100 == 0:
            el = time.time() - t0
            print(f'{len(done)+k}/{len(rows)}  {el/k:.2f} s/clip  eta {el/k*(len(rows)-len(done)-k)/3600:.2f} h', flush=True)
print('done', round(time.time() - t0), 's')
