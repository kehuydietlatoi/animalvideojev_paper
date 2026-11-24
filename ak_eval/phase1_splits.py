"""Phase 1: freeze the AK action-recognition splits (PLAN.md).

Outputs (manifests/phase1/):
  train.jsonl / val.jsonl : official AK train (24,004 clips) split ~90/10 by iterative multi-label stratification
                            (Sechidis et al. 2011), seed 0; every class with >=5 train clips gets >=1 val positive.
  test.jsonl              : official AK test (= val.csv, 6,096 clips). Final numbers only.
  unseen_seed{s}_train.jsonl: seen-only labels, all-unseen clips dropped
  unseen_seed{0,1,2}.json : ~25% held-out classes, stratified by head/middle/tail, each with >=1 val and >=1 test
                            positive. Strict protocol: held-out names never appear in training prompts.
  summary.json            : counts + checks.
Rows: {clip_id, label_ids (sorted ints), family}. Class names = raw AK names from ak_official_actions.json.
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
AR = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset/action_recognition')
ACE = Path('/home/dpham/Documents/donghungpham/phd project/ace/eval/animal_kingdom/data')
OUT = HERE / 'manifests' / 'phase1'
OUT.mkdir(parents=True, exist_ok=True)
VAL_FRAC, SEED, N_CLS = 0.10, 0, 140
UNSEEN_FRAC, UNSEEN_SEEDS = 0.25, (0, 1, 2)

acts = json.load(open(HERE / 'manifests/ak_official_actions.json'))
assert [a['index'] for a in acts] == list(range(N_CLS))
seg = np.array([a['segment'] for a in acts])

def read_csv(p):                                   # frame-level csv -> {clip: sorted label ids}
    clips = {}
    with open(p) as f:
        next(f)
        for line in f:
            parts = line.rstrip('\n').split(' ')
            if parts[0] not in clips:
                clips[parts[0]] = sorted({int(x) for x in parts[4].strip('"').split(',') if x != ''})
    return clips

family = {}
for name in ('train.jsonl', 'val.jsonl', 'test.jsonl'):
    for l in open(ACE / name):
        r = json.loads(l)
        family[r['clip_id']] = r['animal_family']

train_all, test = read_csv(AR / 'annotation/train.csv'), read_csv(AR / 'annotation/val.csv')
vids = sorted(v for v in train_all if train_all[v])
missing = [v for v in vids if not (AR / 'video-002/video' / f'{v}.mp4').exists()]
vids = [v for v in vids if v not in set(missing)]
Y = np.zeros((len(vids), N_CLS), bool)
for i, v in enumerate(vids):
    Y[i, train_all[v]] = True

# ---------- iterative stratification (2 folds: train / val) ----------
rng = np.random.default_rng(SEED)
ratios = np.array([1 - VAL_FRAC, VAL_FRAC])
want_fold = ratios * len(vids)                      # desired #clips per fold
want_lab = np.outer(ratios, Y.sum(0)).astype(float)  # desired #positives per fold per label
fold = np.full(len(vids), -1)
left = np.ones(len(vids), bool)
while left.any():
    cnt = Y[left].sum(0)
    if cnt.max() == 0:                              # clips without labels (none expected)
        for i in np.flatnonzero(left):
            f = int(np.argmax(want_fold)); fold[i] = f; want_fold[f] -= 1
        break
    lab = int(np.argmin(np.where(cnt > 0, cnt, np.inf)))   # rarest remaining label
    idx = np.flatnonzero(left & Y[:, lab])
    rng.shuffle(idx)
    for i in idx:
        d = want_lab[:, lab]
        best = np.flatnonzero(d == d.max())
        if len(best) > 1:
            best = best[want_fold[best] == want_fold[best].max()]
        f = int(rng.choice(best))
        fold[i] = f; left[i] = False
        want_fold[f] -= 1
        want_lab[f, Y[i]] -= 1

# guarantee: every class with >=5 clips has >=1 val positive (move the single-label-est train clip)
moved = []
for c in range(N_CLS):
    if Y[:, c].sum() >= 5 and not (Y[fold == 1, c]).any():
        cand = np.flatnonzero((fold == 0) & Y[:, c])
        i = cand[np.argmin(Y[cand].sum(1))]
        fold[i] = 1; moved.append(c)

def dump(name, ids, labels_of):
    with open(OUT / name, 'w') as f:
        for v in ids:
            f.write(json.dumps(dict(clip_id=v, label_ids=labels_of[v], family=family.get(v, 'unknown'))) + '\n')

tr_ids = [v for v, f in zip(vids, fold) if f == 0]
va_ids = [v for v, f in zip(vids, fold) if f == 1]
dump('train.jsonl', tr_ids, train_all); dump('val.jsonl', va_ids, train_all)
te_ids = sorted(v for v in test if test[v] and (AR / 'video-002/video' / f'{v}.mp4').exists())
dump('test.jsonl', te_ids, test)

def counts(ids, lab):
    c = np.zeros(N_CLS, int)
    for v in ids:
        c[lab[v]] += 1
    return c
c_tr, c_va, c_te = counts(tr_ids, train_all), counts(va_ids, train_all), counts(te_ids, test)

# ---------- unseen-class splits ----------
eligible = (c_va >= 1) & (c_te >= 1) & (c_tr >= 1)
unseen = {}
for s in UNSEEN_SEEDS:
    r = np.random.default_rng(1000 + s)
    held = []
    for g in ('head', 'middle', 'tail'):
        pool = np.flatnonzero((seg == g) & eligible)
        k = int(round(UNSEEN_FRAC * (seg == g).sum()))
        held += sorted(r.choice(pool, k, replace=False).tolist())
    held = sorted(held)
    seen = [c for c in range(N_CLS) if c not in set(held)]
    tr_allneg = sum(1 for v in tr_ids if set(train_all[v]) <= set(held))
    keep = [v for v in tr_ids if not set(train_all[v]) <= set(held)]
    d = dict(seed=s, unseen_ids=held, unseen_names=[acts[c]['action'] for c in held], seen_ids=seen,
             n_unseen_by_segment=dict(Counter(seg[held].tolist())),
             train_clips_dropped_all_labels_unseen=tr_allneg, n_train_clips_kept=len(keep),
             note='Strict: train prompts list only seen names; train clips keep only seen labels; '
                  'train clips whose labels are ALL unseen are DROPPED (decided 2026-11-19). '
                  'Val/test unchanged. Eval: all 140 names compete; report seen mAP, unseen mAP, harmonic mean.')
    with open(OUT / f'unseen_seed{s}_train.jsonl', 'w') as f:
        for v in keep:
            f.write(json.dumps(dict(clip_id=v, label_ids=[c for c in train_all[v] if c not in set(held)],
                                    family=family.get(v, 'unknown'))) + '\n')
    json.dump(d, open(OUT / f'unseen_seed{s}.json', 'w'), indent=1)
    unseen[s] = d

summary = dict(
    n_train=len(tr_ids), n_val=len(va_ids), n_test=len(te_ids), missing_videos=len(missing),
    val_frac=round(len(va_ids) / len(vids), 4), classes_moved_to_val=moved,
    classes_with_train_pos=int((c_tr > 0).sum()), classes_with_val_pos=int((c_va > 0).sum()),
    classes_with_test_pos=int((c_te > 0).sum()),
    classes_ge5_without_val=int(((c_tr + c_va >= 5) & (c_va == 0)).sum()),
    unseen_eligible=int(eligible.sum()),
    mean_labels_per_clip=dict(train=float(np.mean([len(train_all[v]) for v in tr_ids])),
                              val=float(np.mean([len(train_all[v]) for v in va_ids])),
                              test=float(np.mean([len(test[v]) for v in te_ids]))),
    val_share_per_class_median=float(np.median(c_va[(c_tr + c_va) > 0] / (c_tr + c_va)[(c_tr + c_va) > 0])),
    unseen={s: dict(n=len(d['unseen_ids']), by_segment=d['n_unseen_by_segment'],
                    dropped=d['train_clips_dropped_all_labels_unseen'], kept=d['n_train_clips_kept']) for s, d in unseen.items()},
    overlap_seed01=len(set(unseen[0]['unseen_ids']) & set(unseen[1]['unseen_ids'])),
)
json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
