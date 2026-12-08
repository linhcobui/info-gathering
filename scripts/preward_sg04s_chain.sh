#!/usr/bin/env bash
# P_z->future+reward on the shell game 0-4 (user go 2026-11-18): P_z->future (uniformity 0.1, posterior, 20k x 128
# anchors) + a reward head on the future head's outputs (BCE on the cache's per-frame ball `reward`, weight 1); then z
# cached everywhere, lift stores rebuilt, probe, WM 60k x 128 windows, evals (v2, real-lift seen / unseen), figures h4r.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
SMT=sg04s_smt_reward_unif0p1_s0
WM=sg04s_sd3fm_preward_s0
say "stage 1 $SMT"
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --run-name $SMT \
  --target future --coef-unif 0.1 --coef-reward 1 --monitor-episodes 6700:7200 --device $DEV --vram-limit-gb 10 \
  > logs/$SMT.log 2>&1 || { say "stage 1 failed"; exit 1; }
say "cache z"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --device $DEV --cache \
  data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr \
  data/cache/shellgame_eval_wait04_sd3_64px.zarr data/cache/shellgame_eval_sd3_64px.zarr \
  > logs/cache_$SMT.log 2>&1 || { say "cache failed"; exit 1; }
pixi run python scripts/build_shellgame_lift_stores.py > logs/build_lifts_$SMT.log 2>&1 || { say "lift stores failed"; exit 1; }
say "probe"
pixi run python scripts/smt_sd3_probe.py --key smt_z/$SMT --device $DEV > logs/probe_$SMT.log 2>&1; say "probe exit $?"
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key smt_z/$SMT \
  --run-name $WM --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 10 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
for st in v2 lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
pixi run python scripts/plot_exp1_generalisation.py --exp h4r > logs/plot_h4r.log 2>&1
pixi run python scripts/plot_exp1_recall.py --exp h4r --envs sg --sg-split --sg-lifts --xi-min-range 5,29 >> logs/plot_h4r.log 2>&1
say "plots exit $?"
say done
