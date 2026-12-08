#!/usr/bin/env bash
# Inference / uncertainty axis (docs/SHELLGAME_DATA.md 7) for the carried-b WMs: cache each updater's carried b into the
# shellgame_infer latent cache (under the shared cache lock), then eval infer_a (ideal belief 0 / 1/2 / 1/2) and infer_b.
# Usage: scripts/binfo_infer_evals.sh DEVICE UPDATER:WM [UPDATER:WM ...]
cd "$(dirname "$0")/.."
DEV=$1; shift
say() { echo "[$(date '+%F %T')] $*"; }
for p in "$@"; do
  U=${p%%:*}; WM=${p##*:}
  ( flock 9; pixi run python scripts/ball_post_updater_sg.py cache --name $U --device $DEV \
      --cache data/cache/shellgame_infer_sd3_64px.zarr > logs/cache_infer_$U.log 2>&1 ) 9> logs/.smt_cache.lock
  say "cache $U exit $?"
  for st in infer_a infer_b; do
    pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st \
      --max-swaps 3 --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "$WM $st exit $?"
  done
done
say done
