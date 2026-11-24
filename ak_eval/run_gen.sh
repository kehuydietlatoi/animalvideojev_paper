#!/usr/bin/env bash
# Step 23: generative baseline (Qwen3.5-4B, class-name log-likelihood). Val 600 clips (choose mean vs sum, speed),
# then the full official test after the test cache is done. Log runs/gen.log
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev && source ../VideoJev/scripts/env.sh
echo "$(date +%T) gen val 0..600" >> runs/gen.log
for try in 1 2 3; do python gen_baseline.py val 0 600 2>&1 | grep -v "Loading weights" >> runs/gen.log; [ $(wc -l < runs/gen_val/scores.jsonl) -ge 595 ] && break; sleep 30; done
touch runs/GEN_VAL_DONE
until [ -e runs/TESTCACHE_DONE ] || [ -e runs/TESTCACHE_FAILED ]; do sleep 120; done
echo "$(date +%T) gen test (all)" >> runs/gen.log
for try in 1 2 3; do python gen_baseline.py test 2>&1 | grep -v "Loading weights" >> runs/gen.log; [ $(wc -l < runs/gen_test/scores.jsonl) -ge 6080 ] && break; sleep 30; done
touch runs/GEN_TEST_DONE
