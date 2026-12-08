#!/bin/bash
# Trains the 200-demo arms the lane chain had not reached (its lanes were blocked behind the slow VLM rollouts): each
# waits for >= 3 GB free on a GPU for 1 min, trains there. Rollouts + report: scripts/gcbc_n200_fixup.sh.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
log() { echo "[$(date '+%F %T')] $*"; }
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
pick() { while true; do for g in 0 1; do ok=0; for i in 1 2 3 4; do [ $(free_mb $g) -ge 3000 ] && ok=$((ok+1)); sleep 15; done; [ $ok -eq 4 ] && { echo $g; return; }; done; done; }
for spec in "none 0" "priv 1"; do
  set -- $spec; n=v2n200_$1_s$2
  grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null && continue
  g=$(pick); log "$n training on GPU $g"
  pixi run python scripts/gcbc_v2.py train --mem $1 --n-train 200 --name $n --seed $2 --device cuda:$g > logs/$n.train.log 2>&1 &
  sleep 120
done
wait; log "trained"
