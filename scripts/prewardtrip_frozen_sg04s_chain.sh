#!/usr/bin/env bash
# Frozen-z WM from the triplet memory (user go 2026-11-20; docs/TRIPLETLOSS_TESTS.md 6.5): the same recipe as
# sg04s_sd3fm_preward_s0 (scripts/preward_sg04s_chain.sh) but z from sg04s_smt_rewardtrip_unif0p1_s0. z is already
# cached in the train04s + eval_v2 caches; cache it into the old eval + wait04 caches, rebuild the lift stores (they copy
# every smt_z/<run>), then WM 60k x 128 windows, evals v2 / real-lift seen / unseen.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
SMT=sg04s_smt_rewardtrip_unif0p1_s0
WM=sg04s_sd3fm_prewardtrip_s0
say "cache z (old eval + wait04)"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --device $DEV --cache \
  data/cache/shellgame_eval_wait04_sd3_64px.zarr data/cache/shellgame_eval_sd3_64px.zarr \
  > logs/cache2_$SMT.log 2>&1 || { say "cache failed"; exit 1; }
pixi run python scripts/build_shellgame_lift_stores.py > logs/build_lifts_$SMT.log 2>&1 || { say "lift stores failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key smt_z/$SMT \
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 10 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
for st in v2 lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
