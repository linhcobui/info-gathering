#!/usr/bin/env bash
# P_z->future+reward with a FOCAL reward loss (user go 2026-11-19): as sg04s_smt_reward_unif0p1_s0 except the reward
# BCE is weighted by (1 - p_right)^2 and normalised by the weight sum. Stage 1 only, then the reward-head eval
# (eval v2 0-8, no WM). The WM chain needs a separate go.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
SMT=sg04s_smt_rewardfocal_unif0p1_s0
say "stage 1 $SMT"
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --run-name $SMT \
  --target future --coef-unif 0.1 --coef-reward 1 --reward-loss focal --focal-gamma 2 --monitor-episodes 6700:7200 \
  --device $DEV --vram-limit-gb 7.5 > logs/$SMT.log 2>&1 || { say "stage 1 failed"; exit 1; }
say "reward-head eval"
pixi run python scripts/eval_shellgame_reward_head.py --run logdir/smt_sd3/$SMT --max-swaps 8 --device $DEV \
  > logs/rewardhead_$SMT.log 2>&1; say "eval exit $?"
say done
