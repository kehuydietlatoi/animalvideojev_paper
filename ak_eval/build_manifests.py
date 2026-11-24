"""Build VideoJev JSONL manifests from AnimalKingdom.

grounding.jsonl : AK video-grounding test split (all queries), task=grounding
choice.jsonl    : AK action-recognition val split -> 5-way MCQ (1 GT action + 4 non-GT distractors)
"""
import csv, json, random, re, sys
from collections import defaultdict
from pathlib import Path
import openpyxl

AK = Path('/home/dpham/Documents/donghungpham/AnimalKingdomDataset')
OUT = Path(__file__).resolve().parent / 'manifests'
OUT.mkdir(exist_ok=True)
N_QA = int(sys.argv[1]) if len(sys.argv) > 1 else 500
rng = random.Random(0)

# ---------------- grounding ----------------
vg = AK/'video_grounding'
dur = {d['vid']: d['duration'] for d in json.load(open(vg/'annotation/ak_vg_duration.json'))}
vdir = vg/'dataset-002/dataset'
rows, skipped, per_vid = [], 0, defaultdict(int)
for line in open(vg/'annotation/test.txt'):
    line = line.strip()
    if not line:
        continue
    head, sent = line.split('##', 1)
    vid, s, e = head.split()
    s, e = float(s), float(e)
    path = vdir/f'{vid}.mp4'
    if not path.exists() or vid not in dur or e <= s:
        skipped += 1
        continue
    e = min(e, dur[vid])
    rows.append(dict(id=f'{vid}/{per_vid[vid]}', video_key=vid, video_path=str(path), duration=dur[vid],
                     task='grounding', query=sent.strip(), spans=[[s, e]]))
    per_vid[vid] += 1
with open(OUT/'grounding.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r)+'\n')
print(f'grounding: {len(rows)} queries over {len(per_vid)} videos (skipped {skipped})')

# ---------------- choice (action MCQ) ----------------
ar = AK/'action_recognition'
wb = openpyxl.load_workbook(ar/'annotation/df_action.xlsx', read_only=True)
ws = wb.active
hdr = [c.value for c in next(ws.iter_rows(max_row=1))]
actions = {}
for r in ws.iter_rows(min_row=2, values_only=True):
    d = dict(zip(hdr, r))
    actions[int(d['index'])] = str(d['action']).strip()
clips = {}
with open(ar/'annotation/val.csv') as f:
    next(f)
    for line in f:
        parts = line.rstrip('\n').split(' ')
        vid, labels = parts[0], parts[4]
        if vid not in clips:
            clips[vid] = sorted({int(x) for x in labels.strip('"').split(',') if x != ''})
vids = sorted(v for v in clips if (ar/'video-002/video'/f'{v}.mp4').exists() and clips[v])
rng.shuffle(vids)
vids = vids[:N_QA]
qa = []
import av
for vid in vids:
    path = ar/'video-002/video'/f'{vid}.mp4'
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        d = float(st.duration*st.time_base) if st.duration else c.duration/1e6
    gt = clips[vid]
    ans = rng.choice(gt)
    pool = [i for i in actions if i not in gt]
    opts = [ans] + rng.sample(pool, 4)
    rng.shuffle(opts)
    letters = 'ABCDE'
    qa.append(dict(id=f'{vid}/0', video_key=vid, video_path=str(path), duration=round(d, 3), task='choice',
                   query='Which action is the animal performing in this video?',
                   options=[f'{letters[i]}. {actions[o]}.' for i, o in enumerate(opts)],
                   answer_index=opts.index(ans), gt_labels=[actions[g] for g in gt]))
with open(OUT/'choice.jsonl', 'w') as f:
    for r in qa:
        f.write(json.dumps(r)+'\n')
print(f'choice: {len(qa)} MCQs; mean #GT labels {sum(len(clips[v]) for v in vids)/len(vids):.2f}')
