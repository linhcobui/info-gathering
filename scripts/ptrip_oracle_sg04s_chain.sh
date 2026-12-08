#!/usr/bin/env bash
# Oracle-triplet controls (user go 2026-11-20; docs/TRIPLETLOSS_TESTS.md section 10): stage 1 = P_z->future + reward
# + triplet loss on oracle triplets (scripts/build_triplets_oracle_sg.py --mode MODE), same settings as
# sg04s_smt_rewardtrip_unif0p1_s0 (20k x 128, margin 1 x c with c = 1, 32 triplets/step); then z cached (under a lock:
# two chains share the caches and the lift stores), probe, frozen-z WM (recipe of sg04s_sd3fm_preward_s0) and evals.
# Usage: scripts/ptrip_oracle_sg04s_chain.sh MODE TAG DEVICE     e.g. same_reward oracle cuda:0
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=$1; TAG=$2; DEV=${3:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
SMT=sg04s_smt_rewardtrip_${TAG}_s0
WM=sg04s_sd3fm_prewardtrip_${TAG}_s0
TR=outputs/triplet_tests/oracle_$MODE/triplets.json
[ -f $TR ] || pixi run python scripts/build_triplets_oracle_sg.py --mode $MODE --out $TR > logs/build_$SMT.log 2>&1 \
  || { say "build triplets failed"; exit 1; }
say "stage 1 $SMT ($MODE)"
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --run-name $SMT \
  --target future --coef-unif 0.1 --coef-reward 1 --triplets $TR --coef-trip 1 --trip-margin 1 --trip-batch 32 \
  --monitor-episodes 6700:7200 --device $DEV --vram-limit-gb 11 > logs/$SMT.log 2>&1 || { say "stage 1 failed"; exit 1; }
say "cache z + lift stores (waiting for the lock)"
(
  flock 9
  pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --device $DEV --cache \
    data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr \
    data/cache/shellgame_eval_wait04_sd3_64px.zarr data/cache/shellgame_eval_sd3_64px.zarr \
    > logs/cache_$SMT.log 2>&1 || exit 1
  pixi run python scripts/build_shellgame_lift_stores.py > logs/build_lifts_$SMT.log 2>&1 || exit 1
) 9> logs/.smt_cache.lock || { say "cache / lift stores failed"; exit 1; }
pixi run python scripts/smt_sd3_probe.py --key smt_z/$SMT --device $DEV > logs/probe_$SMT.log 2>&1; say "probe exit $?"
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key smt_z/$SMT \
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 10 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
for st in v2 lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
