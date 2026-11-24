#!/usr/bin/env bash
# Step 4 runner (detached): cache train (1 order) then val (3 orders); retry each up to 3x (cache_feats.py resumes);
# then verify both caches. Log: runs/cache.log. Marker: cache/ALL_DONE or cache/FAILED.
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev && source ../VideoJev/scripts/env.sh
LOG=runs/cache.log
for job in "train 1" "val 3"; do
  set -- $job; dir=cache/${1}_o${2}
  for try in 1 2 3 4; do
    echo "$(date +%T) $job: attempt $try" >> $LOG
    python cache_feats.py $1 $2 2>&1 | grep -v "Loading weights" >> $LOG
    python -c "import numpy as np,json,sys,os; d=np.load('$dir/done.npy'); m=json.load(open('$dir/meta.json')); b=json.load(open('$dir/bad.json')) if os.path.exists('$dir/bad.json') else {}; sys.exit(0 if all(x or c in b for x,c in zip(d,m['clip_ids'])) else 1)" 2>/dev/null && break
    [ $try -eq 4 ] && { echo "$(date +%T) $job FAILED" >> $LOG; touch cache/FAILED; exit 1; }
    sleep 30
  done
  python check_cache.py $dir >> $LOG 2>&1
done
echo "$(date +%T) ALL DONE" >> $LOG; touch cache/ALL_DONE
notify-send "VideoJev cache finished" "train + val cached and checked" 2>/dev/null
