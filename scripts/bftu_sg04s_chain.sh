#!/usr/bin/env bash
# Stage 1.5, third try: b RMS-normalised AND uniformity 0.001 (0.1 wiped the ball out of 8-d b); guarded by scripts/bft_guard.sh. (the first run collapsed b to ~0). Stage 1.5 (user go 2026-11-21; docs/CARRIED_B.md): fine-tune the SMT teacher + the stage-1 h with the SD3 flow WM, the WM
# reading the 8-d b through its posterior f_b (post loss both live, uniformity 0.1 on b), 60k x 128 windows (grad-accum 4)
# = the earlier posterior fine-tune recipe with b instead of z. Then: eval this WM on eval v2 0-10; stage 2 = carried
# updater distilled from the fine-tuned teacher's b* (6k steps, BPTT); stage 3 = frozen-memory WM on it; eval v2 0-10.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
FT=sg04s_sd3fm_bftu_posterior_s0
NAME=bpostftu_b8_s0
WM=sg04s_sd3fm_pbpostftu_s0
say "stage 1.5: $FT"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr \
  --smt-finetune logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0 --smt-memory posterior --smt-b-dim 8 \
  --smt-b-init outputs/ball_bottleneck/smtdec_b8_beta0.001/net.pt --coef-post 1.0 --coef-unif 0.001 \
  --run-name $FT --batch-size 128 --grad-accum 4 --steps 60000 --validate-every 4000 --device $DEV \
  > logs/$FT.log 2>&1 || { say "stage 1.5 failed"; exit 1; }
pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$FT --checkpoint final_ema.pt --store v2 --max-swaps 10 \
  --device $DEV > logs/h4_${FT}_v2_n0-10.log 2>&1; say "stage 1.5 WM eval v2 0-10 exit $?"
say "targets"
pixi run python scripts/cache_ft_b_targets.py --run logdir/sd3fm/$FT --device $DEV \
  --cache data/cache/shellgame_train04s_sd3_64px.zarr > logs/targets_$FT.log 2>&1 || { say "targets failed"; exit 1; }
say "stage 2: $NAME"
pixi run python scripts/ball_post_updater_sg.py train --name $NAME --target-key smt_z/${FT}_bstar --steps 6000 \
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
say "stage 3: $WM"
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
