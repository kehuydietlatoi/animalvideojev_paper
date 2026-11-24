#!/usr/bin/env bash
# Watcher for zs_val.py (Phase 1). Every 60 s: if the run finished -> analyze + notify + exit;
# if it died early -> restart it (resumable), at most 3 times. Log: runs/phase1_zs_val.watch.log
cd "$(dirname "$0")"
TARGET=$(wc -l < manifests/phase1/val.jsonl)
OUT=runs/phase1_zs_val/scores.jsonl
LOG=runs/phase1_zs_val.watch.log
restarts=0
start_run() {
  setsid nohup bash -c 'source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh; conda activate videojev && source ../VideoJev/scripts/env.sh && exec python zs_val.py val' >> runs/phase1_zs_val.log 2>&1 < /dev/null &
}
echo "$(date +%T) watcher started, target $TARGET clips" >> "$LOG"
while true; do
  done_n=$(wc -l < "$OUT")
  if [ "$done_n" -ge "$TARGET" ] && ! pgrep -f "python zs_val.py val" > /dev/null; then
    echo "$(date +%T) finished ($done_n clips), analyzing" >> "$LOG"
    source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
    conda activate videojev && python analyze_phase1.py > runs/phase1_zs_val/analysis.txt 2>&1
    echo "$(date +%T) analysis -> runs/phase1_zs_val/metrics.json (exit $?)" >> "$LOG"
    notify-send "VideoJev val run finished" "$done_n clips analyzed" 2>/dev/null
    touch runs/phase1_zs_val/WATCH_DONE
    exit 0
  fi
  if ! pgrep -f "python zs_val.py val" > /dev/null; then
    if [ "$restarts" -ge 3 ]; then
      echo "$(date +%T) died at $done_n clips, restart limit reached - giving up" >> "$LOG"
      touch runs/phase1_zs_val/WATCH_FAILED; exit 1
    fi
    restarts=$((restarts + 1))
    echo "$(date +%T) not running at $done_n clips - restart #$restarts" >> "$LOG"
    start_run; sleep 120
  else
    echo "$(date +%T) running, $done_n/$TARGET" >> "$LOG"
  fi
  sleep 60
done
