#!/bin/bash
# Step 29: wait for the 70 GB MammalNet stream to stop, cut test clips, run VideoJev zero-shot then generative baseline.
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev
source ../VideoJev/scripts/env.sh
M=/home/dpham/Documents/donghungpham/data/mammalnet
until [ -e $M/FETCH_STOPPED_70GB ] || [ -e $M/FETCH_DONE ] || [ -e $M/FETCH_FAILED ]; do sleep 30; done
echo "$(date +%T) cut" >> runs/mn.log
python mn_cut.py >> runs/mn.log 2>&1 || { touch runs/MN_FAILED; exit 1; }
N=$(wc -l < manifests/mammalnet_test.jsonl)
echo "$(date +%T) zs on $N clips" >> runs/mn.log
for try in 1 2 3; do MN_ORDERS=1 python mn_zs.py 2>&1 | grep -v "Loading weights" >> runs/mn.log; [ $(wc -l < runs/mn_zs/scores.jsonl) -ge $((N-10)) ] && break; sleep 30; done
echo "$(date +%T) gen" >> runs/mn.log
for try in 1 2 3; do python mn_gen.py 2>&1 | grep -v "Loading weights" >> runs/mn.log; [ $(wc -l < runs/mn_gen/scores.jsonl) -ge $((N-10)) ] && break; sleep 30; done
echo "$(date +%T) finished" >> runs/mn.log
touch runs/MN_DONE
