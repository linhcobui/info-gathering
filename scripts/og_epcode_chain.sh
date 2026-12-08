#!/usr/bin/env bash
# Episode-code fit test (2026-11-23, docs/OGBAR_B_OBJECTIVE.md): can the WM flow loss ALONE, label-free, store the CoM
# in a free per-episode vector (auto-decoder, 16-d, codes LR 3e-3)? Same recipe as ORACLE2 (P_ctx init, lift 0.5, 50k).
#   EC   ogv4_sd3fm_epcode16_lift_s0        4500 train episodes    4090, after the ep400 extension finishes
#   EC5  ogv4_sd3fm_epcode16_ep500_lift_s0  train episodes 0:500   3060 Ti, after FT2's training-episode eval
# Then: export codes -> smt_z/<run>, per-frame ridge probe of c_view / |c| on eps 0:500, tilt recall on eps 0-499.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
COMMON="--cache data/cache/ogbar_v4_train_sd3_64px.zarr --n-history 8 --horizon 16 --temporal-rope --batch-size 128
  --steps 50000 --lr 1e-4 --validate-every 4000 --lift-key lift_onset --lift-frac 0.5
  --init-wm-from logdir/sd3fm/ogv4_sd3fm_h8f16_s0/final_ema.pt --episode-code 16"
after() {   # R DEV
  pixi run python scripts/export_epcode_og.py logdir/sd3fm/$1 > logs/export_$1.log 2>&1 || { say "$1 export failed"; return 1; }
  pixi run python scripts/probe_raw_memory_og.py smt_z/$1 --episodes 0:500 > logs/probe_raw_$1.log 2>&1
  for args in "" "--control"; do
    pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/${1}_frozen --device $2 --batch 8 --first 0 --last 499 \
      --out figures/ogbar_recall_train $args > logs/axes_og_train_${1}_frozen$(echo "x$args" | tr -dc 'a-z').log 2>&1
    say "$1 train recall '$args': $(grep 'probes, running' logs/axes_og_train_${1}_frozen$(echo "x$args" | tr -dc 'a-z').log | tail -1)"
  done
}
(
  R=ogv4_sd3fm_epcode16_lift_s0
  until grep -q "all done" logs/og_ep400_extend.log; do sleep 60; done
  say "training $R"
  pixi run python scripts/train_sd3fm.py $COMMON --holdout-last 500 --run-name $R --grad-accum 4 --device cuda:0 \
    --vram-limit-gb 8 > logs/$R.log 2>&1 || { say "$R failed"; exit 1; }
  say "$R trained"; after $R cuda:0
) &
(
  R=ogv4_sd3fm_epcode16_ep500_lift_s0
  until grep -q "FT2 train eval" logs/og_post01_chain.log; do sleep 60; done
  say "training $R"
  pixi run python scripts/train_sd3fm.py $COMMON --holdout-last 4500 --run-name $R --grad-accum 2 --device cuda:1 \
    --vram-limit-gb 7.5 > logs/$R.log 2>&1 || { say "$R failed"; exit 1; }
  say "$R trained"; after $R cuda:1
) &
wait; say "all done"
