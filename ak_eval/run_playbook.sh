#!/usr/bin/env bash
# Step 21: val (2,417 clips, name order 0) with the ACE playbook in the prompt -> cache/val_pb_o1. Log runs/playbook_val.log
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate videojev && source ../VideoJev/scripts/env.sh
for try in 1 2 3 4; do
  echo "$(date +%T) attempt $try" >> runs/playbook_val.log
  PLAYBOOK=manifests/ace_R_playbooks.json python cache_feats.py val_pb 1 manifests/phase1/val.jsonl 2>&1 | grep -v "Loading weights" >> runs/playbook_val.log
  python -c "import numpy as np,json,sys,os; d=np.load('cache/val_pb_o1/done.npy'); m=json.load(open('cache/val_pb_o1/meta.json')); b=json.load(open('cache/val_pb_o1/bad.json')) if os.path.exists('cache/val_pb_o1/bad.json') else {}; sys.exit(0 if all(x or c in b for x,c in zip(d,m['clip_ids'])) else 1)" && break
  [ $try -eq 4 ] && { touch runs/PLAYBOOK_FAILED; exit 1; }
  sleep 30
done
python check_cache.py cache/val_pb_o1 >> runs/playbook_val.log 2>&1
touch runs/PLAYBOOK_DONE
