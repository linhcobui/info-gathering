#!/bin/bash
# Retry a 200-demo training until it completes (CUDA OOM on the shared GPUs): wait for >= 3 GB free for 1 min.
cd "$(dirname "$0")/.."; export OGBAR_VER=v5
m=$1 s=$2 n=v2n200_$1_s$2
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
until grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null; do
  for g in 0 1; do ok=0; for i in 1 2 3 4; do [ $(free_mb $g) -ge 3000 ] && ok=$((ok+1)); sleep 15; done
    if [ $ok -eq 4 ]; then echo "[$(date '+%F %T')] $n training on GPU $g"; rm -rf outputs/gcbc/$n
      pixi run python scripts/gcbc_v2.py train --mem $m --n-train 200 --name $n --seed $s --device cuda:$g > logs/$n.train.log 2>&1
      break; fi; done
done; echo "[$(date '+%F %T')] $n trained"
