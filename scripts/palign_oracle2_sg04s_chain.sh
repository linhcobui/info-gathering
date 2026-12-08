#!/usr/bin/env bash
# Align + uniformity with oracle control 2's labels (user go 2026-11-20; docs/TRIPLETLOSS_TESTS.md 10.3): stage 1 =
# P_z->future + reward + align (same-class pairs, weight 1) + uniformity on the labelled batch (weight 1) on the teacher
# memory at o-1 of every ball-revealing end lift (class = lifted cup), 96 labelled frames per step; everything else as
# sg04s_smt_rewardtrip_oracle1_s0. Then z cached (lock), probe, frozen-z WM, evals.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
SMT=sg04s_smt_rewardalign_oracle2_s0
WM=sg04s_sd3fm_prewardalign_oracle2_s0
LAB=outputs/triplet_tests/align_oracle2/align_labels.json
[ -f $LAB ] || pixi run python scripts/build_align_labels_sg.py > logs/build_align_labels.log 2>&1 || { say "labels failed"; exit 1; }
say "stage 1 $SMT"
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --run-name $SMT \
  --target future --coef-unif 0.1 --coef-reward 1 --align-labels $LAB --coef-align 1 --coef-align-unif 1 \
  --align-batch 96 --monitor-episodes 6700:7200 --device $DEV --vram-limit-gb 20 > logs/$SMT.log 2>&1 \
  || { say "stage 1 failed"; exit 1; }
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
