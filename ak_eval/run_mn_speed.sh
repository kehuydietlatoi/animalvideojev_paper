#!/bin/bash
# Step 29 speed check: VideoJev with 1 name order on 60 random clips (both models scored), GPU otherwise idle.
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
source ../VideoJev/scripts/env.sh
MN_ORDERS=1 MN_MANIFEST=manifests/mammalnet_speed60.jsonl MN_OUT=runs/mn_speed_vj python mn_zs.py > runs/mn_speed_vj.log 2>&1 && touch runs/MN_SPEED_DONE || touch runs/MN_SPEED_FAILED
