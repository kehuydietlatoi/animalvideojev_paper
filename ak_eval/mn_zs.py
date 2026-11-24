"""Step 29: MammalNet 12-behaviour zero-shot with VideoJev-4B (scorer head, no training).

Same protocol as AK: fps 8 if clip < 10 s else 4, VideoJev's prepare_video, question 'Which action is the animal
performing in this video?', candidates = the 12 raw MammalNet behaviour names (underscores -> spaces, '.' appended
as for AK), 3 random name orders per clip (seeded by clip id), logits stored in canonical order.
Usage: python mn_zs.py -> runs/mn_zs/scores.jsonl (resumable)
"""
import hashlib, json, sys, time
from pathlib import Path
import av, numpy as np, torch
from transformers import AutoModel, AutoProcessor

HERE = Path(__file__).resolve().parent
ANN = Path('/home/dpham/Documents/donghungpham/data/mammalnet_ann/annotation')
rows = [json.loads(l) for l in open(__import__('os').environ.get('MN_MANIFEST', HERE / 'manifests/mammalnet_test.jsonl'))]
names = [l.split('\t')[0].replace('_', ' ') + '.' for l in open(ANN / 'behavior_to_id.txt')]
C, N_ORDERS = len(names), int(__import__('os').environ.get('MN_ORDERS', 3))
QUESTION = 'Which action is the animal performing in this video?'
out = HERE / __import__('os').environ.get('MN_OUT', 'runs/mn_zs'); out.mkdir(parents=True, exist_ok=True)

def perm_for(clip_id, k):
    seed = int(hashlib.sha256(f'{clip_id}/{k}'.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).permutation(C)

repo = str(HERE.parent / 'models/VideoJev-4B')
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
                                  attn_implementation='flash_attention_2')
model.prepare_for_inference()
mod = sys.modules[type(model).__module__]
log = out / 'scores.jsonl'
done = {json.loads(l)['clip_id'] for l in open(log)} if log.exists() else set()
with open(log, 'a') as f, torch.inference_mode():
    for k, r in enumerate(rows):
        if r['clip_id'] in done:
            continue
        try:
            with av.open(r['path']) as c:
                s = c.streams.video[0]
                dur = float(s.duration * s.time_base) if s.duration is not None else c.duration / 1e6
            fps = 8.0 if dur < 10 else 4.0
            pixels, record = mod.prepare_video(proc, r['path'], fps=fps, max_frames=2048, context=262144)
        except Exception as e:
            print('SKIP', r['clip_id'], type(e).__name__, str(e)[:100], flush=True); continue
        torch.cuda.synchronize(); t0 = time.time()
        feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
        L = []
        for o in range(N_ORDERS):
            perm = perm_for(r['clip_id'], o)
            q = [{'id': r['clip_id'], 'task': 'choice', 'query': QUESTION, 'options': [names[j] for j in perm]}]
            (batch, _), = list(mod.prepare_query_groups(proc, record, q, 262144))
            res = model(**batch, visual_features=feats)
            lg = np.empty(C); lg[perm] = res.logits[0, :C].float().cpu().numpy(); L.append(lg.round(4).tolist())
        torch.cuda.synchronize()
        f.write(json.dumps(dict(clip_id=r['clip_id'], label=r['label'], fps=fps, dur=round(dur, 2), tokens=record['tokens'],
                                t=round(time.time() - t0, 3), logits=L)) + '\n'); f.flush()
        if (k + 1) % 50 == 0:
            print(f'{k+1}/{len(rows)}', flush=True)
print('done')
