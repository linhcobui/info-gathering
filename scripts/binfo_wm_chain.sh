#!/usr/bin/env bash
# Stage 3 for the min-I(h; b) carried b (user go 2026-11-21; docs/CARRIED_B.md "Minimising I(h; b)"): cache the carried b
# of an existing updater (train, eval_v2, wait04, old eval caches; lift stores rebuilt; under the shared cache lock),
# frozen-memory WM with the recipe of sg04s_sd3fm_pbpost_s0 (60k x 128), evals v2 0-10 + real lifts seen / unseen.
# Usage: scripts/binfo_wm_chain.sh UPDATER_NAME WM_RUN DEVICE
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=$1; WM=$2; DEV=$3
say() { echo "[$(date '+%F %T')] $*"; }
say "cache b + lift stores (waiting for the lock)"
(
  flock 9
  pixi run python scripts/ball_post_updater_sg.py cache --name $NAME --device $DEV --cache \
    data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr \
    data/cache/shellgame_eval_wait04_sd3_64px.zarr data/cache/shellgame_eval_sd3_64px.zarr \
    > logs/cache_$NAME.log 2>&1 || exit 1
  pixi run python scripts/build_shellgame_lift_stores.py > logs/build_lifts_$NAME.log 2>&1 || exit 1
) 9> logs/.smt_cache.lock || { say "cache / lift stores failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key smt_z/$NAME \
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 7.5 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store v2 --max-swaps 10 \
  --device $DEV > logs/h4_${WM}_v2_n0-10.log 2>&1; say "eval v2 0-10 exit $?"
for st in lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
