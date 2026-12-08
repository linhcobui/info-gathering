#!/usr/bin/env bash
# Episode code -> DMT carried b (2026-11-24, docs/OGBAR_B_OBJECTIVE.md). The DMT updater
# (b_t = b_{t-1} + MLP([b_{t-1}, enc(x_{t-2..t}), a_{t-1}]), unrolled on its own b from step 0) regresses the
# episode code learned label-free by the WM (scripts/og_epcode_chain.sh); its carried b is then fed to that same frozen
# WM in place of the code. Tilt recall on training episodes 0-499 (headline) and held-out 4500-4999.
#   EC   codes of ogv4_sd3fm_epcode16_lift_s0, DMT on episodes 0:4500   cuda:0
#   EC5  codes of ogv4_sd3fm_epcode16_ep500_lift_s0, DMT on 0:500        cuda:1
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
one() {  # WM_RUN TRAIN_EPS DEV
  WM=$1; TR=$2; DEV=$3; N=ogpost_${WM#ogv4_sd3fm_}; F=${WM}_dmt
  say "DMT $N"
  pixi run python scripts/com_post_updater_og.py train --code-run logdir/sd3fm/$WM --name $N --train-episodes $TR \
    --steps 12000 --device $DEV > logs/$N.log 2>&1 || { say "$N DMT failed"; return 1; }
  pixi run python scripts/com_post_updater_og.py cache --code-run logdir/sd3fm/$WM --name $N --device $DEV \
    > logs/cache_$N.log 2>&1 || { say "$N cache failed"; return 1; }
  pixi run python scripts/swap_memory_key.py logdir/sd3fm/${WM}_frozen smt_z/$N $F > /dev/null
  pixi run python scripts/probe_raw_memory_og.py smt_z/$N --episodes 0:500 > logs/probe_raw_${N}_train.log 2>&1
  pixi run python scripts/probe_raw_memory_og.py smt_z/$N > logs/probe_raw_${N}_heldout.log 2>&1
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$F --device $DEV --batch 8 --first 0 --last 499 \
    --out figures/ogbar_recall_train > logs/axes_og_train_$F.log 2>&1
  say "$F train recall: $(grep 'probes, running' logs/axes_og_train_$F.log | tail -1)"
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$F --device $DEV --batch 8 > logs/axes_og_$F.log 2>&1
  say "$F held-out recall: $(grep 'probes, running' logs/axes_og_$F.log | tail -1)"
}
one ogv4_sd3fm_epcode16_lift_s0 0:4500 cuda:0 &
one ogv4_sd3fm_epcode16_ep500_lift_s0 0:500 cuda:1 &
wait; say "all done"
