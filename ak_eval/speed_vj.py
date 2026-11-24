"""Step 25: clean speed of VideoJev-4B (GPU otherwise idle), same timing window as gen_baseline.py:
from prepared pixels to the 140 class scores (vision encoding + one forward, 1 name order). First 200 test clips.
Usage: python speed_vj.py -> runs/speed_vj.json"""
import hashlib, json, sys, time
from pathlib import Path
import av, numpy as np, torch
from transformers import AutoModel, AutoProcessor
HERE = Path(__file__).resolve().parent
VID = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition/video-002/video')
rows = [json.loads(l) for l in open(HERE / 'manifests/phase1/test.jsonl')][:200]
acts = json.load(open(HERE / 'manifests/ak_official_actions.json'))
names = [a['action'].strip().rstrip('.') + '.' for a in acts]; C = len(names)
def perm_for(clip_id, k):
    seed = int(hashlib.sha256(f'{clip_id}/{k}'.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).permutation(C)
repo = str(HERE.parent / 'models/VideoJev-4B')
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
                                  attn_implementation='flash_attention_2'); model.prepare_for_inference()
mod = sys.modules[type(model).__module__]
T = []
with torch.inference_mode():
    for r in rows:
        path = str(VID / f"{r['clip_id']}.mp4")
        with av.open(path) as c:
            s = c.streams.video[0]; dur = float(s.duration * s.time_base) if s.duration is not None else c.duration / 1e6
        pixels, record = mod.prepare_video(proc, path, fps=8.0 if dur < 10 else 4.0, max_frames=2048, context=262144)
        torch.cuda.synchronize(); t0 = time.time()
        feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
        q = [{'id': r['clip_id'], 'task': 'choice', 'query': 'Which action is the animal performing in this video?',
              'options': [names[j] for j in perm_for(r['clip_id'], 0)]}]
        (batch, _), = list(mod.prepare_query_groups(proc, record, q, 262144))
        model(**batch, visual_features=feats)
        torch.cuda.synchronize(); T.append((r['clip_id'], time.time() - t0))
t = np.array([x[1] for x in T[5:]])       # drop 5 warm-up clips
g = {json.loads(l)['clip_id']: json.loads(l) for l in open(HERE / 'runs/gen_test/scores.jsonl')}
tg = np.array([g[c]['t_prefix'] + g[c]['t_score'] for c, _ in T[5:]])
res = dict(n=len(t), vj_mean=float(t.mean()), vj_median=float(np.median(t)), gen_mean_same_clips=float(tg.mean()),
           gen_median_same_clips=float(np.median(tg)), speedup_mean=float(tg.mean() / t.mean()))
print(res); json.dump(dict(res, per_clip=T), open(HERE / 'runs/speed_vj.json', 'w'), indent=1)
