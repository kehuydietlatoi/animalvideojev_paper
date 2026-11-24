"""Does a higher frame rate help VideoJev on short AnimalKingdom action clips?

Same clips / question / 139 options as ace_playbook_test.py arm A (question only, no playbook);
only the sampling fps changes. Baseline 2 fps logits come from runs/playbook_<start>_<end>/scores.jsonl.
Usage: python fps_test.py START N FPS [FPS ...]
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel, AutoProcessor

ACE = Path('/home/dpham/Documents/donghungpham/phd project/ace')
VID = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition/video-002/video')
HERE = Path(__file__).resolve().parent
start, n, fpss = int(sys.argv[1]), int(sys.argv[2]), [float(x) for x in sys.argv[3:]]
out = HERE/'runs'/f'fps_{start}_{start+n}'; out.mkdir(parents=True, exist_ok=True)
base = {json.loads(l)['i']: json.loads(l) for l in open(HERE/'runs'/f'playbook_{start}_{start+n}'/'scores.jsonl')}

labels = json.load(open(ACE/'eval/animal_kingdom/data/action_labels.json'))
options = [l.replace('_', ' ').capitalize() + '.' for l in labels]
rows = [json.loads(l) for l in open(ACE/'eval/animal_kingdom/data/test.jsonl')][start:start+n]
QUESTION = 'Which action is the animal performing in this video?'

repo = '/home/dpham/Documents/donghungpham/videojev/models/VideoJev-4B'
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16,
    device_map={'': 'cuda:0'}, attn_implementation='flash_attention_2')
model.prepare_for_inference()
mod = sys.modules[type(model).__module__]
CTX = 262144

def score(path, fps):
    pixels, record = mod.prepare_video(proc, path, fps=fps, max_frames=2048, context=CTX)
    feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
    q = [{'id': 'q', 'task': 'choice', 'query': QUESTION, 'options': options}]
    (batch, _), = list(mod.prepare_query_groups(proc, record, q, CTX))
    o = model(**batch, visual_features=feats)
    k = int(o.score_mask[0].sum())
    return o.logits[0, :k].float().cpu().numpy(), record

done = set()
log = out/'scores.jsonl'
if log.exists():
    done = {json.loads(l)['i'] for l in open(log)}
t0 = time.time()
with open(log, 'a') as f, torch.inference_mode():
    for i, r in enumerate(rows):
        if i in done:
            continue
        path = str(VID/f"{r['clip_id']}.mp4")
        if i < 3:   # reproducibility: 2 fps here must equal the saved baseline
            l2, _ = score(path, 2.0)
            assert np.allclose(l2, base[i]['logits_A'], atol=2e-3), f'2fps mismatch on clip {i}'
        rec = dict(i=i, clip_id=r['clip_id'], family=r['animal_family'], gt=r['action_labels'])
        for fps in fpss:
            lg, record = score(path, fps)
            rec[f'logits_{fps:g}'] = [round(float(x), 4) for x in lg]
            rec[f'steps_{fps:g}'] = record['grid_thw'][0]          # temporal steps seen by the model
            rec['duration'] = round(record['sampled_duration'], 3)
        f.write(json.dumps(rec) + '\n'); f.flush()
        if i % 50 == 0:
            print(f'{i}/{n} {time.time()-t0:.0f}s', flush=True)
print('done', round(time.time()-t0), 's')
