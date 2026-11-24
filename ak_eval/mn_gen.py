"""Step 29 (MammalNet copy of gen_baseline.py, step 23): generative baseline — original Qwen3.5-4B (VideoJev-4B's base) scoring class names by log-likelihood.

Same frames as VideoJev (VideoJev's prepare_video: 8 fps if clip < 10 s else 4 fps, same resolution budget), same
question, and the same 140 raw AK names listed in the prompt in name order 0 (perm_for(clip_id, 0), as in the caches).
Per clip: one prefix forward (video + question + option list + assistant turn), then the cache is branched and every
class name is scored as the answer: score_c = mean log P(name tokens | prefix) (also the sum is stored).
Zero-shot, no training. Also records wall-clock time per clip (prefix / scoring).

MammalNet: 12 raw behaviour names (underscores -> spaces), rows from manifests/mammalnet_test.jsonl, label = int.
Usage: python mn_gen.py -> runs/mn_gen/scores.jsonl (resumable)
"""
import copy, hashlib, json, sys, time
from pathlib import Path
import av, numpy as np, torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.video_utils import VideoMetadata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VID = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition/video-002/video')
rows = [json.loads(l) for l in open(__import__('os').environ.get('MN_MANIFEST', HERE / 'manifests/mammalnet_test.jsonl'))]
ANN = Path('/home/dpham/Documents/donghungpham/data/mammalnet_ann/annotation')
names = [l.split('\t')[0].replace('_', ' ') for l in open(ANN / 'behavior_to_id.txt')]
C = len(names)
QUESTION = 'Which action is the animal performing in this video?'
CHUNK = 35                                        # names scored per branched batch
out = HERE / __import__('os').environ.get('MN_OUT', 'runs/mn_gen'); out.mkdir(parents=True, exist_ok=True)

def perm_for(clip_id, k):                         # identical to cache_feats.py
    seed = int(hashlib.sha256(f'{clip_id}/{k}'.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).permutation(C)

prepare_video = get_class_from_dynamic_module('processing_videojev.prepare_video', str(ROOT / 'models/VideoJev-4B'))
base = str(ROOT / 'models/Qwen3.5-4B')
proc = AutoProcessor.from_pretrained(base)
tok = proc.tokenizer
model = Qwen3_5ForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
                                                         attn_implementation='flash_attention_2').eval()
name_ids = [tok.encode(n, add_special_tokens=False) for n in names]

def branch(cache, n):
    """Repeat a batch-1 hybrid cache n times (full-attention KV + linear-attention conv/recurrent states)."""
    for layer in cache.layers:
        if hasattr(layer, 'keys'):
            layer.batch_repeat_interleave(n)
            continue
        for attr in ('conv_states', 'recurrent_states'):
            store = getattr(layer, attr, None)
            keys = range(len(store)) if isinstance(store, list) else (list(store) if isinstance(store, dict) else [])
            for k in keys:
                if isinstance(store[k], torch.Tensor):
                    store[k] = store[k].repeat_interleave(n, dim=0)
    return cache

def build_inputs(pixels, record, perm):
    grid = record['grid_thw']
    meta = VideoMetadata(total_num_frames=record['frames'], fps=record.get('effective_fps', record['fps']),
                         frames_indices=list(range(record['frames'])))
    replacement = proc.replace_video_token(dict(video_grid_thw=np.asarray([[grid[0], 2, 2]]), video_metadata=[meta]), video_idx=0)
    prompt = (f'{QUESTION}\nOptions:\n' + '\n'.join(names[j] for j in perm) +
              '\nAnswer with the name of the action from the list.')
    msgs = [dict(role='user', content=[dict(type='video', video='provided_in_memory'), dict(type='text', text=prompt)])]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    replaced, _ = proc.get_text_with_replacements([text], [], [replacement], [])
    value = proc(text=replaced, return_tensors='pt')
    slots = value['input_ids'][0] == proc.video_token_id
    repeats = torch.ones(value['input_ids'].shape[1], dtype=torch.long)
    repeats[slots] = grid[1] * grid[2] // 4
    ids = torch.repeat_interleave(value['input_ids'], repeats, dim=1)
    types = torch.repeat_interleave(value['mm_token_type_ids'], repeats, dim=1)
    return dict(input_ids=ids.cuda(), mm_token_type_ids=types.cuda(), pixel_values_videos=pixels.cuda(),
                video_grid_thw=torch.tensor([grid]).cuda())

log = out / 'scores.jsonl'
done = {json.loads(l)['clip_id'] for l in open(log)} if log.exists() else set()
with open(log, 'a') as f, torch.inference_mode():
    for k, r in enumerate(rows):
        if r['clip_id'] in done:
            continue
        path = Path(r['path'])
        try:
            with av.open(str(path)) as c:
                s = c.streams.video[0]
                dur = float(s.duration * s.time_base) if s.duration is not None else c.duration / 1e6
            fps = 8.0 if dur < 10 else 4.0
            pixels, record = prepare_video(proc, path, fps=fps, max_frames=2048, context=262144)
        except Exception as e:
            print('SKIP', r['clip_id'], type(e).__name__, flush=True); continue
        torch.cuda.synchronize(); t0 = time.time()
        inp = build_inputs(pixels, record, perm_for(r['clip_id'], 0))
        try:
            pre = model(**inp, use_cache=True, logits_to_keep=1)   # only the last position (full logits of a long video prefix = 40 GB)
        except torch.OutOfMemoryError:                              # prefix alone does not fit (~190k+ tokens on 48 GB): skip + record
            pre = None; torch.cuda.empty_cache()
            print('SKIP OOM_PREFIX', r['clip_id'], inp['input_ids'].shape[1], flush=True)
            with open(out / 'skipped_oom.jsonl', 'a') as fs:
                fs.write(json.dumps(dict(clip_id=r['clip_id'], n_prefix=int(inp['input_ids'].shape[1]), stage='prefix')) + '\n')
            del inp; continue
        first = torch.log_softmax(pre.logits[0, -1].float(), -1)                 # predicts the first answer token
        cache0 = pre.past_key_values
        torch.cuda.synchronize(); t1 = time.time()
        mean, total = np.zeros(C), np.zeros(C)
        chunk = max(1, min(CHUNK, 140000 // inp['input_ids'].shape[1]))   # ~140k cached token-copies per batch
        a, failed = 0, False
        while a < C:
            idx = list(range(a, min(C, a + chunk)))
            seqs = [name_ids[c] for c in idx]
            L = max(len(x) for x in seqs)
            ids = torch.full((len(idx), L), tok.pad_token_id or 0, dtype=torch.long)
            for i, x in enumerate(seqs):
                ids[i, :len(x)] = torch.tensor(x)
            try:
                cache = branch(copy.deepcopy(cache0), len(idx))
                o = model(input_ids=ids.cuda(), past_key_values=cache, use_cache=True)
            except torch.OutOfMemoryError:
                cache = o = None; torch.cuda.empty_cache()
                if chunk == 1:
                    failed = True; break
                chunk = max(1, chunk // 2); continue
            lp = torch.log_softmax(o.logits.float(), -1)                             # [B, L, V]
            for i, x in enumerate(seqs):
                ll = [first[x[0]].item()] + [lp[i, j - 1, x[j]].item() for j in range(1, len(x))]
                mean[idx[i]], total[idx[i]] = np.mean(ll), np.sum(ll)
            del cache, o, lp
            a += len(idx)
        if failed:
            del cache0, pre; torch.cuda.empty_cache()
            print('SKIP OOM', r['clip_id'], inp['input_ids'].shape[1], flush=True)
            with open(out / 'skipped_oom.jsonl', 'a') as fs:
                fs.write(json.dumps(dict(clip_id=r['clip_id'], n_prefix=int(inp['input_ids'].shape[1]), stage='branch')) + '\n')
            continue
        torch.cuda.synchronize(); t2 = time.time()
        f.write(json.dumps(dict(clip_id=r['clip_id'], label=r['label'], fps=fps,
                                n_prefix=int(inp['input_ids'].shape[1]), t_prefix=round(t1 - t0, 3),
                                t_score=round(t2 - t1, 3), mean=[round(x, 4) for x in mean],
                                sum=[round(x, 4) for x in total])) + '\n')
        f.flush()
        if (k + 1) % 100 == 0:
            print(f'{k+1}/{len(rows)}', flush=True)
print('done')
