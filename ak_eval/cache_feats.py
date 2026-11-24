"""Step 4: cache frozen VideoJev-4B hidden states for head-only training (PLAN.md).

Per clip and per order: the last-layer hidden states that the scorer head reads -
  decide  [2560]       state at <|decide|>          (head query)
  options [140, 2560]  state at each <|option_end|> (head keys), stored in CANONICAL class order
plus the permutation used (perm[j] = class shown at position j) and the live zero-shot logits (canonical order),
so every cached clip can be re-checked: head(cache) must equal the live logits.
Name order: a different random permutation per clip and per order index (seeded by clip_id), raw AK names.
fps: 8 if clip < 10 s else 4 (chosen on val, step 12). fp16 memmaps, resumable (done.npy flushed every 50 clips).

Usage: python cache_feats.py SPLIT N_ORDERS [MANIFEST [UNSEEN_JSON]]   e.g.  train 1  |  val 3
UNSEEN_JSON (strict unseen protocol): the prompt lists only that split's seen names; options/logits are stored for
those classes only, in canonical order of meta['class_ids'].
"""
import hashlib, json, sys, time
from pathlib import Path
import av, numpy as np, torch
from torch import nn
from transformers import AutoModel, AutoProcessor

HERE = Path(__file__).resolve().parent
VID = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition/video-002/video')
split, n_orders = sys.argv[1], int(sys.argv[2])
manifest = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / 'manifests/phase1' / f'{split}.jsonl'
rows = [json.loads(l) for l in open(manifest)]
acts = json.load(open(HERE / 'manifests/ak_official_actions.json'))
names = [a['action'].strip().rstrip('.') + '.' for a in acts]
class_ids = list(range(len(names)))
if len(sys.argv) > 4:                              # strict unseen protocol: seen names only
    class_ids = json.load(open(sys.argv[4]))['seen_ids']
    names = [names[c] for c in class_ids]
C, H, N = len(names), 2560, len(rows)
QUESTION = 'Which action is the animal performing in this video?'
PB_PATH = __import__('os').environ.get('PLAYBOOK')   # optional: prepend the ACE family playbook (steps 7/10 format)
PB = json.load(open(PB_PATH))['playbooks'] if PB_PATH else None
def query_for(r):
    if PB is None:
        return QUESTION
    fam = r['family']
    return (f'Guidelines learned for recognizing {fam.replace("_", " ")} actions:\n{PB[fam]}\n\n'
            f'Question: {QUESTION}')
out = HERE / 'cache' / f'{split}_o{n_orders}'; out.mkdir(parents=True, exist_ok=True)

def perm_for(clip_id, k):
    seed = int(hashlib.sha256(f'{clip_id}/{k}'.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).permutation(C)

def mm(name, shape, dtype):
    p = out / f'{name}.npy'
    if p.exists():
        return np.load(p, mmap_mode='r+')
    return np.lib.format.open_memmap(p, mode='w+', dtype=dtype, shape=shape)

opts = mm('options', (N, n_orders, C, H), np.float16)
dec = mm('decide', (N, n_orders, H), np.float16)
perms = mm('perm', (N, n_orders, C), np.int16)
logits = mm('logits', (N, n_orders, C), np.float32)
fps_arr = mm('fps', (N,), np.float32)
done_p = out / 'done.npy'
done = np.load(done_p) if done_p.exists() else np.zeros(N, bool)
bad_p = out / 'bad.json'                      # unreadable videos: skipped, listed here, excluded from training
bad = json.load(open(bad_p)) if bad_p.exists() else {}
json.dump(dict(split=split, manifest=str(manifest), n=N, n_orders=n_orders, class_ids=class_ids, clip_ids=[r['clip_id'] for r in rows],
               names=names, playbook=PB_PATH, fps_rule='8 if duration<10s else 4', question=QUESTION,
               head='VideoJev-4B CosineDecisionHead (q: decide, k: options, 512-d, scale 10, scalar bias)'),
          open(out / 'meta.json', 'w'))

repo = '/home/dpham/Documents/donghungpham/videojev/models/VideoJev-4B'
proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16,
                                  device_map={'': 'cuda:0'}, attn_implementation='flash_attention_2')
model.prepare_for_inference()
mod = sys.modules[type(model).__module__]
CTX = 262144

class Capture(nn.Module):                     # records exactly what the head reads
    def __init__(self, head):
        super().__init__(); self.inner = head
    def forward(self, pairs, queries):
        self.pairs, self.queries = pairs, queries
        return self.inner(pairs, queries)
model.head = Capture(model.head)

t0, k = time.time(), 0
with torch.inference_mode():
    for i, r in enumerate(rows):
        if done[i] or r['clip_id'] in bad:
            continue
        path = str(VID / f"{r['clip_id']}.mp4")
        try:
            with av.open(path) as c:
                s = c.streams.video[0]
                dur = float(s.duration * s.time_base) if s.duration is not None else c.duration / 1e6
            fps = 8.0 if dur < 10 else 4.0
            pixels, record = mod.prepare_video(proc, path, fps=fps, max_frames=2048, context=CTX)
        except Exception as e:
            bad[r['clip_id']] = f'{type(e).__name__}: {e}'[:300]
            json.dump(bad, open(bad_p, 'w'), indent=1)
            print('SKIP unreadable', r['clip_id'], bad[r['clip_id']][:120], flush=True)
            continue
        feats = model.encode_video(pixels, torch.tensor([record['grid_thw']]))
        for o in range(n_orders):
            perm = perm_for(r['clip_id'], o)
            q = [{'id': r['clip_id'], 'task': 'choice', 'query': query_for(r), 'options': [names[j] for j in perm]}]
            (batch, _), = list(mod.prepare_query_groups(proc, record, q, CTX))
            res = model(**batch, visual_features=feats)
            n = int(res.score_mask[0].sum()); assert n == C
            P = model.head.pairs[0, :C].float().cpu().numpy()          # [C, H] in shown order
            opts[i, o, perm] = P.astype(np.float16)
            dec[i, o] = model.head.queries[0].float().cpu().numpy().astype(np.float16)
            perms[i, o] = perm
            lg = np.empty(C, np.float32); lg[perm] = res.logits[0, :C].float().cpu().numpy()
            logits[i, o] = lg
        fps_arr[i] = fps
        done[i] = True; k += 1
        if k % 50 == 0:
            for a in (opts, dec, perms, logits, fps_arr):
                a.flush()
            np.save(done_p, done)
        if k % 200 == 0:
            el = time.time() - t0
            print(f'{int(done.sum())}/{N}  {el/k:.2f} s/clip  eta {el/k*(N-done.sum())/3600:.2f} h', flush=True)
for a in (opts, dec, perms, logits, fps_arr):
    a.flush()
np.save(done_p, done)
print('done', int(done.sum()), '/', N, 'skipped', len(bad), round(time.time() - t0), 's')
