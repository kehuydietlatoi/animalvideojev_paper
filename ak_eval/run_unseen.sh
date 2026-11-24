#!/usr/bin/env bash
# Step 18: strict unseen-class test. Per seed: cache (retry x4) -> verify -> 5 heads -> summary.
# After seed 0, apply the continue rule (FINDINGS step 18). Log: runs/unseen.log
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev && source ../VideoJev/scripts/env.sh
LOG=runs/unseen.log
declare -A FLOOR=([0]=16.3 [1]=15.9 [2]=18.9)
for s in 0 1 2; do
  dir=cache/train_u${s}_o1
  for try in 1 2 3 4; do
    echo "$(date +%T) seed $s cache attempt $try" >> $LOG
    python cache_feats.py train_u$s 1 manifests/phase1/unseen_seed${s}_train.jsonl manifests/phase1/unseen_seed${s}.json 2>&1 | grep -v "Loading weights" >> $LOG
    python -c "import numpy as np,json,sys,os; d=np.load('$dir/done.npy'); m=json.load(open('$dir/meta.json')); b=json.load(open('$dir/bad.json')) if os.path.exists('$dir/bad.json') else {}; sys.exit(0 if all(x or c in b for x,c in zip(d,m['clip_ids'])) else 1)" 2>/dev/null && break
    [ $try -eq 4 ] && { echo "$(date +%T) seed $s cache FAILED" >> $LOG; touch runs/UNSEEN_FAILED; exit 1; }
    sleep 30
  done
  python check_cache.py $dir >> $LOG 2>&1
  for cfg in "u_A --head jev --loss bce --lr 1e-3" \
             "u_nonorm_wide --head jev --no_norm --proj_dim 2560 --init random --lr 3e-4" \
             "u_res_nonorm_wide --head jev_res --no_norm --proj_dim 2560 --lr 3e-4" \
             "u_hyb --head jev_lin --loss bce --lr 1e-3" \
             "u_linear --head linear --loss asl --lr 3e-4"; do
    set -- $cfg; name=${1}_s$s; shift
    echo "$(date +%T) seed $s train $name $*" >> $LOG
    python train_head.py --name $name --train $dir --unseen_seed $s --epochs 40 "$@" 2>&1 | grep -E "epoch 0|best val|Error|Traceback|assert" >> $LOG
  done
  python - $s ${FLOOR[$s]} > runs/unseen_seed${s}_summary.txt 2>&1 <<'PY'
import json, sys
s, floor = int(sys.argv[1]), float(sys.argv[2])
print(f'seed {s}  (zero-shot unseen floor {floor})')
print(f"{'head':22s} {'all':>6s} {'seen':>6s} {'unseen':>6s} {'H':>6s}  best-ep")
best = 0
for h in ('u_A', 'u_nonorm_wide', 'u_res_nonorm_wide', 'u_hyb', 'u_linear'):
    m = json.load(open(f'runs/head/{h}_s{s}/metrics.json')); b = m['best_val']
    ep = max(m['curve'], key=lambda c: c['mAP_seen'])['epoch']
    print(f"{h:22s} " + ' '.join(f"{b[k]*100:6.1f}" for k in ('mAP', 'mAP_seen', 'mAP_unseen', 'mAP_H')) + f"  {ep}")
    if h != 'u_linear': best = max(best, b['mAP_unseen'] * 100)
print(f'best open-vocab unseen mAP {best:.1f}; continue rule (>= floor+3 = {floor+3:.1f}):', 'PASS' if best >= floor + 3 else 'FAIL')
PY
  cat runs/unseen_seed${s}_summary.txt >> $LOG
  if [ $s -eq 0 ] && grep -q "FAIL" runs/unseen_seed0_summary.txt; then
    echo "$(date +%T) seed 0 failed the continue rule - stopping (no seeds 1-2)" >> $LOG; touch runs/UNSEEN_STOPPED; exit 0
  fi
done
echo "$(date +%T) all seeds done" >> $LOG; touch runs/UNSEEN_DONE
