#!/usr/bin/env bash
# Extend both shell-game DreamerV3 runs from 85k to 170k (constant LR, so resume == longer training),
# one after the other on GPU 0, then score fit3 + infer at 170k (eval v2 is the chain's own final eval).
set -uo pipefail
cd "$(dirname "$0")/.."
PIXI=$HOME/.pixi/bin/pixi
A=logdir/world_model/dreamerv3_shellgame/2026-11-05_00-18-31_seed0
B=logdir/world_model/dreamerv3_shellgame05/2026-11-05_12-29-11_seed0
for spec in "train_shellgame $A" "train_shellgame05 $B"; do
  set -- $spec; CONFIG=$1; L=$2
  echo "=== $(date) resume $L ($CONFIG) to 170k"
  LOGDIR=$L CONFIG=$CONFIG STEPS=170000 BATCH=64 SEED=0 RESUME=auto CUDA_VISIBLE_DEVICES=0 \
    bash scripts/dreamerv3_shellgame_chain.sh > $L/chain_resume.log 2>&1 || { echo "chain failed for $L"; continue; }
  for e in fit3 infer; do
    CUDA_VISIBLE_DEVICES=0 $PIXI run python scripts/eval_shellgame.py --$e \
      --checkpoint $L/checkpoints/wm_latest.pt --out $L/eval_shellgame/${e}_k16_step170000 \
      > $L/eval_${e}_170k.log 2>&1 || echo "$e eval failed for $L"
  done
  echo "=== $(date) done $L"
done
