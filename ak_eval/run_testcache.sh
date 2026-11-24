#!/usr/bin/env bash
# Step 23: official test split (6,096 clips x 3 orders), question only -> cache/test_o3. Log runs/test_cache.log
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev && source ../VideoJev/scripts/env.sh
for try in 1 2 3 4; do
  echo "$(date +%T) attempt $try" >> runs/test_cache.log
  python cache_feats.py test 3 manifests/phase1/test.jsonl 2>&1 | grep -v "Loading weights" >> runs/test_cache.log
  python -c "import numpy as np,json,sys,os; d=np.load('cache/test_o3/done.npy'); m=json.load(open('cache/test_o3/meta.json')); b=json.load(open('cache/test_o3/bad.json')) if os.path.exists('cache/test_o3/bad.json') else {}; sys.exit(0 if all(x or c in b for x,c in zip(d,m['clip_ids'])) else 1)" && break
  [ $try -eq 4 ] && { touch runs/TESTCACHE_FAILED; exit 1; }
  sleep 30
done
python check_cache.py cache/test_o3 >> runs/test_cache.log 2>&1
touch runs/TESTCACHE_DONE
