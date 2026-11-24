#!/usr/bin/env bash
# Step 22: finalize the closed-set hybrid recipe on val (regularisation, epochs, seeds). Log runs/step22.log
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
B="--head jev_lin --loss bce --lr 1e-3"
while read -r name args; do
  [ -z "$name" ] && continue
  echo "$(date +%T) == $name $args" >> runs/step22.log
  python train_head.py --name c_$name $B $args 2>&1 | grep -E "best val|Error|Traceback" >> runs/step22.log
done <<'CFG'
base_s0 --epochs 40 --seed 0
base_s1 --epochs 40 --seed 1
base_s2 --epochs 40 --seed 2
ep20 --epochs 20
ep80 --epochs 80
wd0.1 --epochs 40 --wd 0.1
wd0.5 --epochs 40 --wd 0.5
do0.2 --epochs 40 --dropout 0.2
do0.5 --epochs 40 --dropout 0.5
do0.5_wd0.1 --epochs 40 --dropout 0.5 --wd 0.1
lr3e-4_do0.5 --epochs 40 --dropout 0.5 --lr 3e-4
CFG
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh; conda activate videojev
python - >> runs/step22.log 2>&1 <<'PY'
import json, glob
print(f"{'run':16s} {'mAP':>6s} {'head':>6s} {'mid':>6s} {'tail':>6s} {'micro':>6s} {'F1@1':>6s} {'F1thr':>6s} best-ep")
for f in sorted(glob.glob('runs/head/c_*/metrics.json')):
    m=json.load(open(f)); b=m['best_val']; ep=max(m['curve'], key=lambda c: c['mAP'])['epoch']
    print(f"{f.split('/')[2][2:]:16s} " + ' '.join(f"{b[k]*100:6.2f}" for k in ('mAP','mAP_head','mAP_middle','mAP_tail','microAP','F1_top1','F1_thr')) + f"  {ep}")
PY
touch runs/head/STEP22_DONE
