#!/usr/bin/env bash
# VLM-label align + TIME-MATCHED uniformity on the carried b (user 2026-11-20; docs/CARRIED_B.md): the bvlm_b8_s0 run with
# one change, uniformity only between labelled frames in the same 6-frame bin of t. Control = bctl_b8_s0 (exists).
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
NAME=btm_b8_s0
WM=sg04s_sd3fm_pbtm_s0
say "updater $NAME"
pixi run python scripts/ball_post_updater_sg.py train --name $NAME --init bpost_b8_s0 --steps 3000 --lr 3e-4 \
  --align-labels outputs/ball_post/vlm_labels.json --coef-align 1 --coef-unif-b 1 --align-batch 192 --time-bin 6 \
  --device $DEV > logs/$NAME.log 2>&1 || { say "updater failed"; exit 1; }
say "$NAME: $(python3 -c "import json;m=json.load(open('outputs/ball_post/$NAME/metrics.json'));print(m['depth_eval_v2_selffit'])")"
say "cache + lift stores (waiting for the lock)"
(
  flock 9
  pixi run python scripts/ball_post_updater_sg.py cache --name $NAME --device $DEV --cache \
    data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr \
    data/cache/shellgame_eval_wait04_sd3_64px.zarr data/cache/shellgame_eval_sd3_64px.zarr \
    > logs/cache_$NAME.log 2>&1 || exit 1
  pixi run python scripts/build_shellgame_lift_stores.py > logs/build_lifts_$NAME.log 2>&1 || exit 1
) 9> logs/.smt_cache.lock || { say "cache / lift stores failed"; exit 1; }
until ! pgrep -f "eval_shellgame_sd3.py --run logdir/sd3fm/sg04s_sd3fm_pbvlm_s0" > /dev/null; do sleep 30; done
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key smt_z/$NAME \
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 10 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store v2 --max-swaps 10 \
  --device $DEV > logs/h4_${WM}_v2_n0-10.log 2>&1; say "eval v2 0-10 exit $?"
say done
