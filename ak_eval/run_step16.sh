#!/usr/bin/env bash
# Step 16: (a) per-class residual head, (b) hybrid Jev + linear head. Log: runs/step16.log
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
for cfg in "a_res_bce_lr1e-3 --head jev_res --loss bce --lr 1e-3" "a_res_bce_lr3e-4 --head jev_res --loss bce --lr 3e-4" \
           "a_res_asl_lr1e-3 --head jev_res --loss asl --lr 1e-3" \
           "b_hyb_bce_lr1e-3 --head jev_lin --loss bce --lr 1e-3" "b_hyb_bce_lr3e-4 --head jev_lin --loss bce --lr 3e-4" \
           "b_hyb_asl_lr3e-4 --head jev_lin --loss asl --lr 3e-4" "linear_asl_e40_lr1e-3 --head linear --loss asl --lr 1e-3"; do
  set -- $cfg
  echo "$(date +%T) == $cfg" >> runs/step16.log
  python train_head.py --name $cfg --epochs 40 2>&1 | grep -E "best val|Error|Traceback|epoch 0" >> runs/step16.log
done
touch runs/head/STEP16_DONE
