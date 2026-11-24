"""Does the VACE playbook help VideoJev? Paired on the VACE held-out pool.

Pool   : ACE test.jsonl[520:6096] == the pool behind eval_new/full_{A,R}.json (verified: GT + family align 5576/5576).
Arms   : VJ-A  question only                       (VideoJev zero-shot)
         VJ-R  arm-R playbook (N23 routed + pruned birds, step_150 split) prepended to the question
Same 139 ACE labels as options, same video features for both arms, separate forward passes.
Scores : raw per-option logits (independent cosine scores).
Usage  : python ace_playbook_test.py START N [FPS=2] [ARMS=AR]
         (FPS != 2 writes to runs/playbook_<start>_<end>_fps<FPS>/)
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel, AutoProcessor

ACE = Path('/home/dpham/Documents/donghungpham/phd project/ace')
VID = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition/video-002/video')
HERE = Path(__file__).resolve().parent
start, n = int(sys.argv[1]), int(sys.argv[2])
FPS = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
ARMS = tuple(sys.argv[4]) if len(sys.argv) > 4 else ('A', 'R')
out = HERE/'runs'/(f'playbook_{start}_{start+n}' + ('' if FPS == 2 else f'_fps{FPS:g}'))
out.mkdir(parents=True, exist_ok=True)

labels = json.load(open(ACE/'eval/animal_kingdom/data/action_labels.json'))
options = [l.replace('_', ' ').capitalize() + '.' for l in labels]
rows = [json.loads(l) for l in open(ACE/'eval/animal_kingdom/data/test.jsonl')][start:start+n]
PB = json.load(open(HERE/'manifests/ace_R_playbooks.json'))['playbooks']
QUESTION = 'Which action is the animal performing in this video?'
def query(arm, fam):
    if arm == 'A':
        return QUESTION
    return (f'Guidelines learned for recognizing {fam.replace("_", " ")} actions:\n{PB[fam]}\n\n'
            f'Question: {QUESTION}')

repo = '/home/dpham/Documents/donghungpham/videojev/models/VideoJev-4B'
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16,
    device_map={'': 'cuda:0'}, attn_implementation='flash_attention_2')
model.prepare_for_inference()
mod = sys.modules[type(model).__module__]
CTX = 262144

done = {}
log = out/'scores.jsonl'
if log.exists():                                    # resumable
    for l in open(log):
        d = json.loads(l); done[d['i']] = d
t0 = time.time()
with open(log, 'a') as f, torch.inference_mode():
    for i, r in enumerate(rows):
        if i in done:
            continue
        pixels, record = mod.prepare_video(proc, str(VID/f"{r['clip_id']}.mp4"), fps=FPS, max_frames=2048, context=CTX)
        feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
        rec = dict(i=i, clip_id=r['clip_id'], family=r['animal_family'], gt=r['action_labels'], fps=FPS,
                   duration=round(record['sampled_duration'], 3))
        for arm in ARMS:
            q = [{'id': r['clip_id'], 'task': 'choice', 'query': query(arm, r['animal_family']), 'options': options}]
            (batch, _), = list(mod.prepare_query_groups(proc, record, q, CTX))
            o = model(**batch, visual_features=feats)
            k = int(o.score_mask[0].sum())
            rec[f'logits_{arm}'] = [round(x, 4) for x in o.logits[0, :k].float().cpu().tolist()]
        f.write(json.dumps(rec) + '\n'); f.flush()
        if i % 50 == 0:
            print(f'{i}/{n} {time.time()-t0:.0f}s', flush=True)
print('done', round(time.time()-t0), 's')
