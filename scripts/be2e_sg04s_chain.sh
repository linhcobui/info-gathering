#!/usr/bin/env bash
# The fix (user go 2026-11-20; docs/CARRIED_B.md): carried updater trained end to end through the frozen SMT decoder
# with the KL bottleneck (no b* target), then cache mu as smt_z/be2e_b8_s0, frozen-memory WM (recipe of
# sg04s_sd3fm_preward_s0), evals v2 0-10 + real lifts.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
NAME=be2e_b8_s0
WM=sg04s_sd3fm_pbe2e_s0
say "updater $NAME"
pixi run python scripts/ball_e2e_updater_sg.py train --name $NAME --steps 20000 --device $DEV > logs/$NAME.log 2>&1 \
  || { say "updater failed"; exit 1; }
say "$(python3 -c "import json;print(json.load(open('outputs/ball_post/$NAME/metrics.json'))['depth_eval_v2'])")"
say "cache + lift stores (waiting for the lock)"
(
  flock 9
  pixi run python scripts/ball_e2e_updater_sg.py cache --name $NAME --device $DEV --cache \
    data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr \
    data/cache/shellgame_eval_wait04_sd3_64px.zarr data/cache/shellgame_eval_sd3_64px.zarr \
    > logs/cache_$NAME.log 2>&1 || exit 1
  pixi run python scripts/build_shellgame_lift_stores.py > logs/build_lifts_$NAME.log 2>&1 || exit 1
) 9> logs/.smt_cache.lock || { say "cache / lift stores failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key smt_z/$NAME \
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 10 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store v2 --max-swaps 10 \
  --device $DEV > logs/h4_${WM}_v2_n0-10.log 2>&1; say "eval v2 0-10 exit $?"
for st in lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
