#!/usr/bin/env bash
# 2026-11-12 night: the 10k-step students on 500 episodes underfit (loss 0.07 vs 0.04; 10 passes over the data
# against 100 for the 50-episode test run). Retrain both at 10k (to get val predictions) and 100k steps (~100 passes),
# selection = F1 vs Qwen on the 48 Qwen-labelled episodes outside 0-499 (no truth, no test episodes).
set -euo pipefail
cd "$(dirname "$0")/.."
for t in cos box; do
  for st in 10000 100000; do
    tag=${t}_500; [ $st = 100000 ] && tag=${t}_500_100k
    echo "[$(date '+%F %T')] train $tag"
    pixi run python scripts/event_memory_student.py train --target $t --tag $tag --steps $st --device cuda:0 > logs/event_memory_student_${tag}.log 2>&1
    pixi run python scripts/event_memory_student.py compare --tag $tag > logs/event_memory_student_compare_${tag}.log 2>&1
  done
done
echo "[$(date '+%F %T')] done"
