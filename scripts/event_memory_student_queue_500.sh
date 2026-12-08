#!/usr/bin/env bash
# Queued 2026-11-12: once Qwen has labelled episodes 0-499, retrain both students (raised cosine, 3-frame box) on
# them (--train-range 0-499 default), on the 4090 that Qwen frees, then compare vs Qwen and vs truth.
set -euo pipefail
cd "$(dirname "$0")/.."
until grep -q "\] done" logs/event_memory_g1red_0_499_chain.log; do sleep 60; done
n=$(ls outputs/event_memory/g1_v3red/annotate/ | awk '{e=substr($0,3,5)+0; if (e<=499) c++} END {print c}')
echo "[$(date '+%F %T')] annotation done; $n Qwen-labelled episodes in 0-499"
for t in cos box; do
  echo "[$(date '+%F %T')] train $t"
  pixi run python scripts/event_memory_student.py train --target $t --tag ${t}_500 --device cuda:0 > logs/event_memory_student_${t}_500.log 2>&1
  pixi run python scripts/event_memory_student.py compare --tag ${t}_500 > logs/event_memory_student_compare_${t}_500.log 2>&1
done
echo "[$(date '+%F %T')] done"
