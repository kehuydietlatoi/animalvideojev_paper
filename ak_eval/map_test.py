"""Paper-comparable AK action-recognition mAP for VideoJev (zero-shot).

Official test split (6,096 clips = AK val.csv = ACE test.jsonl, verified), all 140 official action names as options,
GT from official label indices. Question only, adaptive fps (8 fps if clip < 10 s, else 4 fps).
Scores = raw per-option logits. Resumable. Usage: python map_test.py [START N]
"""
import json, sys, time
from pathlib import Path
import av, numpy as np, torch
from transformers import AutoModel, AutoProcessor

HERE = Path(__file__).resolve().parent
VID = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition/video-002/video')
rows = [json.loads(l) for l in open('/home/dpham/Documents/donghungpham/phd project/ace/eval/animal_kingdom/data/test.jsonl')]
if len(sys.argv) > 2:
    rows = rows[int(sys.argv[1]):int(sys.argv[1]) + int(sys.argv[2])]
acts = json.load(open(HERE/'manifests/ak_official_actions.json'))
assert [a['index'] for a in acts] == list(range(140))
options = [a['action'].strip().rstrip('.') + '.' for a in acts]
QUESTION = 'Which action is the animal performing in this video?'
out = HERE/'runs'/'map_official_adapt8'; out.mkdir(parents=True, exist_ok=True)

repo = '/home/dpham/Documents/donghungpham/videojev/models/VideoJev-4B'
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16,
    device_map={'': 'cuda:0'}, attn_implementation='flash_attention_2')
model.prepare_for_inference()
mod = sys.modules[type(model).__module__]
CTX = 262144

log = out/'scores.jsonl'
done = {d['clip_id'] for d in map(json.loads, open(log)) if d['fps'] == (8.0 if d['duration'] < 10 else 4.0)} if log.exists() else set()
t0, k = time.time(), 0
with open(log, 'a') as f, torch.inference_mode():
    for r in rows:
        if r['clip_id'] in done:
            continue
        path = str(VID/f"{r['clip_id']}.mp4")
        with av.open(path) as c:
            s = c.streams.video[0]
            dur = float(s.duration * s.time_base) if s.duration is not None else c.duration / 1e6
        fps = 8.0 if dur < 10 else 4.0
        pixels, record = mod.prepare_video(proc, path, fps=fps, max_frames=2048, context=CTX)
        feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
        q = [{'id': r['clip_id'], 'task': 'choice', 'query': QUESTION, 'options': options}]
        (batch, _), = list(mod.prepare_query_groups(proc, record, q, CTX))
        o = model(**batch, visual_features=feats)
        n = int(o.score_mask[0].sum())
        f.write(json.dumps(dict(clip_id=r['clip_id'], label_ids=r['label_ids'], family=r['animal_family'],
                                duration=round(dur, 3), fps=fps,
                                logits=[round(float(x), 4) for x in o.logits[0, :n].float().cpu()])) + '\n')
        f.flush(); k += 1
        if k % 200 == 0:
            el = time.time() - t0
            print(f'{len(done)+k}/{len(rows)}  {el/k:.2f} s/clip  eta {el/k*(len(rows)-len(done)-k)/3600:.2f} h', flush=True)
print('done', round(time.time() - t0), 's')
