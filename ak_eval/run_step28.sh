#!/bin/bash
# Step 28: retrain linear + hybrid recipe on the test-like val split and on a random-val control split.
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
for sp in testlike random; do
  python train_head.py --name tv_${sp}_linear --head linear --loss asl --lr 3e-4 --epochs 40 --tv_split manifests/phase1/tv_${sp}.json > runs/head/tv_${sp}_linear.log 2>&1 || { touch runs/STEP28_FAILED; exit 1; }
  python train_head.py --name tv_${sp}_hyb --head jev_lin --loss bce --lr 1e-3 --wd 0.01 --epochs 80 --tv_split manifests/phase1/tv_${sp}.json > runs/head/tv_${sp}_hyb.log 2>&1 || { touch runs/STEP28_FAILED; exit 1; }
done
touch runs/STEP28_DONE
