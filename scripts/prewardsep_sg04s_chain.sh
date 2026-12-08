#!/usr/bin/env bash
# P_z->future+reward with a SEPARATE reward trunk (user go 2026-11-19, 3060 Ti): as sg04s_smt_reward_unif0p1_s0 (plain
# BCE, weight 1) but the reward has its own causal transformer (same shape as the observation trunk). Activation
# checkpointing to fit 8 GB (same maths). Stage 1, z cached into the eval-v2 cache, probe, reward-head eval (no WM).
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:1}
say() { echo "[$(date '+%F %T')] $*"; }
SMT=sg04s_smt_rewardsep_unif0p1_s0
say "stage 1 $SMT"
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --run-name $SMT \
  --target future --coef-unif 0.1 --coef-reward 1 --reward-trunk separate --checkpoint-activations \
  --monitor-episodes 6700:7200 --device $DEV --vram-limit-gb 7.5 > logs/$SMT.log 2>&1 || { say "stage 1 failed"; exit 1; }
say "reward-head eval"
pixi run python scripts/eval_shellgame_reward_head.py --run logdir/smt_sd3/$SMT --max-swaps 8 --device $DEV \
  > logs/rewardhead_$SMT.log 2>&1; say "eval exit $?"
say "cache z (eval v2) + probe"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --device $DEV --cache \
  data/cache/shellgame_eval_v2_sd3_64px.zarr > logs/cache_$SMT.log 2>&1 && \
pixi run python scripts/smt_sd3_probe.py --key smt_z/$SMT --device $DEV > logs/probe_$SMT.log 2>&1; say "probe exit $?"
say done
