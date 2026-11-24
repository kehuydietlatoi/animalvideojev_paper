#!/usr/bin/env bash
# Step 17: test why (a) fails - query width, normalization, fixed scale. All BCE, 40 epochs. Log: runs/step17.log
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
for cfg in "t_rand512 --head jev --init random" \
           "t_learnscale --head jev --learn_scale" \
           "t_wide2560 --head jev --proj_dim 2560" \
           "t_nonorm --head jev --no_norm --init random" \
           "t_nonorm_wide --head jev --no_norm --proj_dim 2560" \
           "t_res_nonorm_wide --head jev_res --no_norm --proj_dim 2560"; do
  set -- $cfg
  for lr in 1e-3 3e-4; do
    echo "$(date +%T) == $cfg --lr $lr" >> runs/step17.log
    python train_head.py --name ${1}_lr$lr ${@:2} --lr $lr --epochs 40 2>&1 | grep -E "best val|Error|Traceback" >> runs/step17.log
  done
done
touch runs/head/STEP17_DONE
