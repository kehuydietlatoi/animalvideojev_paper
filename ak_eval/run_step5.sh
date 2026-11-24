#!/usr/bin/env bash
# Waits for the step-4 cache (cache/ALL_DONE), then runs the step-5 head-only grid. Log: runs/step5.log
cd "$(dirname "$0")"
until [ -e cache/ALL_DONE ]; do [ -e cache/FAILED ] && exit 1; sleep 120; done
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
for cfg in "A_bce --head jev --loss bce" "A_asl --head jev --loss asl" "A_bce_randinit --head jev --loss bce --init random" \
           "linear_bce --head linear --loss bce" "linear_asl --head linear --loss asl"; do
  echo "$(date +%T) == $cfg" >> runs/step5.log
  python train_head.py --name $cfg --epochs 10 >> runs/step5.log 2>&1
done
python - >> runs/step5.log 2>&1 <<'PY'
import json, glob
print(f"{'run':16s} {'mAP':>6s} {'head':>6s} {'mid':>6s} {'tail':>6s} {'F1@1':>6s} {'F1@2':>6s} {'F1thr':>6s}  (val, init mAP)")
for f in sorted(glob.glob('runs/head/*/metrics.json')):
    m = json.load(open(f)); b = m['best_val']
    print(f"{f.split('/')[2]:16s} " + ' '.join(f"{b[k]*100:6.2f}" for k in ('mAP','mAP_head','mAP_middle','mAP_tail','F1_top1','F1_top2','F1_thr')) + f"  ({m['init_val']['mAP']*100:.2f})")
PY
touch runs/head/STEP5_DONE
notify-send "VideoJev step 5 finished" "head-only grid done: runs/step5.log" 2>/dev/null
