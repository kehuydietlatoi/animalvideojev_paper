#!/bin/bash
# Step 30: LoRA B, one config (rank 16, 1 epoch), resumable; then best checkpoint on val (3 orders) and test (3 orders).
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
source ../VideoJev/scripts/env.sh
N=B_r16; L=runs/lora/$N.log; mkdir -p runs/lora
for try in 1 2 3; do
  echo "$(date +%T) train try $try" >> $L
  python train_lora.py --name $N --rank 16 --epochs 1 --accum 16 --eval_every 450 --save_every 50 2>&1 | grep --line-buffered -v "Loading weights" >> $L
  [ -e runs/lora/$N/metrics.json ] && break; sleep 60
done
[ -e runs/lora/$N/metrics.json ] || { touch runs/LORA_FAILED; exit 1; }
echo "$(date +%T) eval val o3" >> $L
python train_lora.py --name $N --eval val --orders 3 2>&1 | grep --line-buffered -v "Loading weights" >> $L
echo "$(date +%T) eval test o3" >> $L
python train_lora.py --name $N --eval test --orders 3 2>&1 | grep --line-buffered -v "Loading weights" >> $L
echo "$(date +%T) finished" >> $L
touch runs/LORA_DONE
