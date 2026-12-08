#!/usr/bin/env bash
# P_states on the shell game 0-4 (user go 2026-11-21; docs/ABLATIONS.md 12d): carried z_t in R^24 trained to Qwen's
# face-value belief at every frame (KL), cache log b_hat as smt_z/pstates_qwen24_s0 (train, eval_v2, wait04, old eval
# caches; lift stores rebuilt; under the shared cache lock), frozen-memory WM with the recipe of
# sg04s_sd3fm_pbpost_s0 / sg04s_sd3fm_preward_s0 (60k x 128, AdaLN memory), evals v2 / real lifts seen / unseen.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
NAME=pstates_qwen24_s0
WM=sg04s_sd3fm_pstates_s0
say "updater $NAME"
pixi run python scripts/pstates_updater_sg.py train --name $NAME --steps 6000 --device $DEV > logs/$NAME.log 2>&1 \
  || { say "updater failed"; exit 1; }
say "cache z + lift stores (waiting for the lock)"
(
  flock 9
  pixi run python scripts/pstates_updater_sg.py cache --name $NAME --device $DEV --cache \
    data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr \
    data/cache/shellgame_eval_wait04_sd3_64px.zarr data/cache/shellgame_eval_sd3_64px.zarr \
    > logs/cache_$NAME.log 2>&1 || exit 1
  pixi run python scripts/build_shellgame_lift_stores.py > logs/build_lifts_$NAME.log 2>&1 || exit 1
) 9> logs/.smt_cache.lock || { say "cache / lift stores failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key smt_z/$NAME \
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 7.5 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
for st in v2 lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
