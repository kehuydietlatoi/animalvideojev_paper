#!/bin/bash
# Step 29 resume: generative baseline after the prefix-OOM crash (skips + logs clips whose prefix does not fit).
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
source ../VideoJev/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date +%T) gen resume (OOM-skip)" >> runs/mn.log
python mn_gen.py 2>&1 | grep -v "Loading weights" >> runs/mn.log && touch runs/MN_GEN_DONE || touch runs/MN_GEN_FAILED
echo "$(date +%T) gen resume finished" >> runs/mn.log
