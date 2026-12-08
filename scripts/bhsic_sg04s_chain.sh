#!/usr/bin/env bash
# b independent of time (user go 2026-11-20; docs/CARRIED_B.md): fine-tune bpost_b8_s0 for 3k steps with the b* MSE +
# 1 x normalised HSIC(b, t) (frames after the start lift). Control = bctl_b8_s0 (same 3k steps, b* only); its time read-out
# is recomputed here. Then cache, frozen-memory WM on the 4090 once free, eval v2 0-10.
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
NAME=bhsict_b8_s0
WM=sg04s_sd3fm_pbhsict_s0
say "updater $NAME (cuda:1)"
pixi run python scripts/ball_post_updater_sg.py train --name $NAME --init bpost_b8_s0 --steps 3000 --lr 3e-4 \
  --coef-hsic-t 1 --device cuda:1 > logs/$NAME.log 2>&1 || { say "updater failed"; exit 1; }
say "$NAME: $(python3 -c "import json;m=json.load(open('outputs/ball_post/$NAME/metrics.json'));print(m['depth_eval_v2_selffit'], 'time bin', round(m['time_bin_from_b'],3), 'chance', round(m['time_bin_chance'],3))")"
pixi run python scripts/ball_post_updater_sg.py train --name bctl_tcheck_b8_s0 --init bpost_b8_s0 --steps 3000 --lr 3e-4 \
  --device cuda:1 > logs/bctl_tcheck_b8_s0.log 2>&1
say "control: $(python3 -c "import json;m=json.load(open('outputs/ball_post/bctl_tcheck_b8_s0/metrics.json'));print(m['depth_eval_v2_selffit'], 'time bin', round(m['time_bin_from_b'],3))")"
say "cache + lift stores (waiting for the lock)"
(
  flock 9
  pixi run python scripts/ball_post_updater_sg.py cache --name $NAME --device cuda:1 --cache \
    data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr \
    data/cache/shellgame_eval_wait04_sd3_64px.zarr data/cache/shellgame_eval_sd3_64px.zarr \
    > logs/cache_$NAME.log 2>&1 || exit 1
  until ! pgrep -f "eval_shellgame_sd3.py --run logdir/sd3fm/sg04s_sd3fm_pbtm_s0" > /dev/null; do sleep 30; done
  pixi run python scripts/build_shellgame_lift_stores.py > logs/build_lifts_$NAME.log 2>&1 || exit 1
) 9> logs/.smt_cache.lock || { say "cache / lift stores failed"; exit 1; }
until grep -qE "\] done|failed" logs/btm_sg04s_chain.log; do sleep 60; done
say "WM $WM (cuda:0)"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key smt_z/$NAME \
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device cuda:0 --vram-limit-gb 10 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store v2 --max-swaps 10 \
  --device cuda:0 > logs/h4_${WM}_v2_n0-10.log 2>&1; say "eval v2 0-10 exit $?"
say done
