"""Step 29: cut MammalNet composition-test clips from the downloaded source videos.

Clip <ytid> = the single annotated segment of that video; clip <ytid>_<k> = annotations[k-1] (verified: the label
of annotations[k-1] equals test.csv's behaviour for 549/549 such clips, and all 3,292 single clips have 1 annotation).
Only source videos present in data/mammalnet/full_videos are used (user: download ~70 GB = random subset). Every
source video is decoded; undecodable / truncated ones are skipped and listed. Cut = frames with start <= t <= end,
re-encoded with PyAV (libx264, crf 18, source fps).
Usage: python mn_cut.py -> data/mammalnet/test_clips/*.mp4 + manifests/mammalnet_test.jsonl (+ mammalnet_cut_log.json)
"""
import json
from fractions import Fraction
from pathlib import Path
import av

HERE = Path(__file__).resolve().parent
ANN = Path('/home/dpham/Documents/donghungpham/data/mammalnet_ann/annotation')
SRC = Path('/home/dpham/Documents/donghungpham/data/mammalnet/full_videos')
DST = Path('/home/dpham/Documents/donghungpham/data/mammalnet/test_clips'); DST.mkdir(parents=True, exist_ok=True)
det = json.load(open(ANN / 'detection_annotations.json'))
beh = [l.split('\t')[0] for l in open(ANN / 'behavior_to_id.txt')]

def cut(src, dst, s, e):
    with av.open(str(src)) as inp:
        vs = inp.streams.video[0]
        rate = vs.average_rate or Fraction(25)
        with av.open(str(dst), 'w') as out:
            os_ = out.add_stream('libx264', rate=rate)
            os_.width, os_.height, os_.pix_fmt = vs.codec_context.width // 2 * 2, vs.codec_context.height // 2 * 2, 'yuv420p'
            os_.options = {'crf': '18', 'preset': 'veryfast'}
            tb = Fraction(1, 1) / Fraction(rate).limit_denominator(100000)
            os_.codec_context.time_base = tb
            inp.seek(int(max(0.0, s - 1.0) / vs.time_base), stream=vs, backward=True)
            n = 0
            for f in inp.decode(vs):
                t = float(f.pts * vs.time_base) if f.pts is not None else None
                if t is None or t < s:
                    continue
                if t > e:
                    break
                f = f.reformat(width=os_.width, height=os_.height, format='yuv420p')
                f.pts, f.time_base = n, tb
                for p in os_.encode(f):
                    out.mux(p)
                n += 1
            for p in os_.encode():
                out.mux(p)
    return n

rows, log = [], {'skipped_missing_source': 0, 'bad_source': {}, 'too_few_frames': []}
for line in open(ANN / 'composition/test.csv'):
    path, b, g = line.split()
    clip = path.split('/')[-1][:-4]
    base, k = (clip, 1) if clip in det else (clip.rsplit('_', 1)[0], int(clip.rsplit('_', 1)[1]))
    src = SRC / f'{base}.mp4'
    if not src.exists():
        log['skipped_missing_source'] += 1; continue
    if base in log['bad_source']:
        continue
    a = det[base]['annotations'][k - 1]
    assert a['label'].replace(' ', '_') == beh[int(b)], (clip, a['label'], beh[int(b)])
    s, e = a['segment']
    dst = DST / f'{clip}.mp4'
    try:
        n = cut(src, dst, s, e) if not dst.exists() else -1
    except Exception as ex:
        log['bad_source'][base] = f'{type(ex).__name__}: {ex}'[:200]; dst.unlink(missing_ok=True); continue
    if 0 <= n < 4:
        log['too_few_frames'].append(clip); dst.unlink(missing_ok=True); continue
    rows.append(dict(clip_id=clip, path=str(dst), label=int(b), genus=int(g), segment=[s, e], source=base,
                     genus_name=det[base]['taxnomy'][0].get('genus')))
with open(HERE / 'manifests/mammalnet_test.jsonl', 'w') as f:
    f.writelines(json.dumps(r) + '\n' for r in rows)
log['kept'] = len(rows)
json.dump(log, open(HERE / 'manifests/mammalnet_cut_log.json', 'w'), indent=1)
print({k: (len(v) if isinstance(v, (dict, list)) else v) for k, v in log.items()})
