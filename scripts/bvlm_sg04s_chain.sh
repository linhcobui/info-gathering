#!/usr/bin/env bash
# VLM-test labels -> align + uniformity on the carried b (user go 2026-11-20, nothing privileged; docs/CARRIED_B.md §9).
# Fine-tune the b* updater (bpost_b8_s0) for 3k steps with b* MSE + align + uniformity at the VLM-labelled frames
# (bvlm_b8_s0), and the matched control with the b* MSE only (bctl_b8_s0); then cache bvlm, frozen-memory WM, evals.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
NAME=bvlm_b8_s0
WM=sg04s_sd3fm_pbvlm_s0
[ -f outputs/ball_post/vlm_labels.json ] || pixi run python scripts/build_vlm_ball_labels_sg.py > logs/build_vlm_ball_labels.log 2>&1
say "updaters: $NAME (align + uniformity) and bctl_b8_s0 (control)"
pixi run python scripts/ball_post_updater_sg.py train --name $NAME --init bpost_b8_s0 --steps 3000 --lr 3e-4 \
  --align-labels outputs/ball_post/vlm_labels.json --coef-align 1 --coef-unif-b 1 --device $DEV > logs/$NAME.log 2>&1 &
P1=$!
pixi run python scripts/ball_post_updater_sg.py train --name bctl_b8_s0 --init bpost_b8_s0 --steps 3000 --lr 3e-4 \
  --device $DEV > logs/bctl_b8_s0.log 2>&1 &
P2=$!
wait $P1 || { say "updater failed"; exit 1; }
wait $P2
for n in $NAME bctl_b8_s0; do
  say "$n: $(python3 -c "import json;m=json.load(open('outputs/ball_post/$n/metrics.json'));print(m['depth_eval_v2_selffit'], 'lifts', round(m['lifts_seen']['ball_from_carried_b'],3), round(m['lifts_unseen']['ball_from_carried_b'],3))")"
done
say "cache + lift stores (waiting for the lock)"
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
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 10 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store v2 --max-swaps 10 \
  --device $DEV > logs/h4_${WM}_v2_n0-10.log 2>&1; say "eval v2 0-10 exit $?"
for st in lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
