"""VideoJev-4B zero-shot on the ACE/VACE multi-label AK action task.

All 140 action names are given as options of a single choice question; the per-option softmax
is used as a class-score vector. Reports:
  * continuous mAP (official AK get_map on scores; how SlowFast/X3D are scored)
  * ACE-style binary mAP (exactly ACE data_processor.evaluate_accuracy: 0/1 predicted label sets)
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import average_precision_score
from transformers import AutoModel, AutoProcessor

ACE = Path('/home/dpham/Documents/donghungpham/phd project/ace/eval/animal_kingdom/data')
data_file = sys.argv[1] if len(sys.argv) > 1 else 'train_400_linux.jsonl'
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
out = Path(__file__).resolve().parent/'runs'/f'ace_{Path(data_file).stem}'
out.mkdir(parents=True, exist_ok=True)
labels = json.load(open(ACE/'action_labels.json'))
idx = {l: i for i, l in enumerate(labels)}
options = [l.replace('_', ' ').capitalize() + '.' for l in labels]
rows = [json.loads(l) for l in open(ACE/data_file)][:limit]

repo = '/home/dpham/Documents/donghungpham/videojev/models/VideoJev-4B'
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16,
    device_map={'': 'cuda:0'}, attn_implementation='flash_attention_2')
model.prepare_for_inference()

mod = sys.modules[type(model).__module__]          # remote-code module exposing the processing helpers

def score_clip(path, q, fps=2.0, max_frames=2048, context=262144):
    """Same as model.predict_video, but also returns raw per-option logits (independent cosine scores)."""
    pixels, record = mod.prepare_video(proc, path, fps=fps, max_frames=max_frames, context=context)
    feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
    (batch, _), = list(mod.prepare_query_groups(proc, record, q, context))
    o = model(**batch, visual_features=feats)
    n = int(o.score_mask[0].sum())
    return o.logits[0, :n].float().cpu().numpy(), o.probabilities[0, :n].float().cpu().numpy()

Y = np.zeros((len(rows), len(labels)), np.float32); S = np.zeros_like(Y); L = np.zeros_like(Y)
t0 = time.time()
with open(out/'scores.jsonl', 'w') as f:
    for i, r in enumerate(rows):
        for l in r['action_labels'].split(','):
            Y[i, idx[l.strip()]] = 1
        q = [{'id': r['clip_id'], 'task': 'choice', 'options': options,
              'query': 'Which action is the animal performing in this video?'}]
        with torch.inference_mode():
            L[i], S[i] = score_clip(r['video_path'], q)
        if i < 3:   # verification: new path must match the released predict_video
            ref = model.predict_video(proc, r['video_path'], q, fps=2.0, max_frames=2048, context=262144)[0]['probabilities']
            assert np.allclose(S[i], ref, atol=1e-5) and L[i].argmax() == S[i].argmax(), 'path mismatch'
        top = np.argsort(-S[i])[:5]
        f.write(json.dumps(dict(clip_id=r['clip_id'], gt=r['action_labels'], family=r.get('animal_family'),
                                top5=[[labels[j], round(float(S[i, j]), 4)] for j in top])) + '\n')
        if i % 50 == 0: print(f'{i}/{len(rows)} {time.time()-t0:.0f}s', flush=True)
np.save(out/'logits.npy', L); np.save(out/'scores.npy', S); np.save(out/'labels.npy', Y)

def get_map(pred, y):  # official AK / SlowFast get_map
    act = ~np.all(y == 0, axis=0)
    return float(np.mean(average_precision_score(y[:, act], pred[:, act], average=None))), int(act.sum())

rep = {'n': len(rows), 'sec_per_clip': round((time.time()-t0)/len(rows), 3)}
rep['mAP_raw_logits'], rep['active_classes'] = get_map(L, Y)
rep['mAP_softmax'] = get_map(S, Y)[0]
rep['floor_mAP_predict_nothing'] = get_map(np.zeros_like(S), Y)[0]
rep['floor_mAP_random_scores'] = get_map(np.random.default_rng(0).random(S.shape), Y)[0]
for k in (1, 2, 3):                          # ACE-style: binary predicted label set
    B = np.zeros_like(S); B[np.arange(len(S))[:, None], np.argsort(-S, 1)[:, :k]] = 1
    rep[f'ACE_binary_mAP_top{k}'] = get_map(B, Y)[0]
rep['top1_in_gt_acc'] = float(Y[np.arange(len(S)), S.argmax(1)].mean())
rep['top5_hit'] = float((np.take_along_axis(Y, np.argsort(-S, 1)[:, :5], 1).sum(1) > 0).mean())
json.dump(rep, open(out/'metrics.json', 'w'), indent=1); print(json.dumps(rep, indent=1))
