#!/usr/bin/env bash
# Rest of scripts/og_ecdmt_chain.sh for EC (its cache step hit a string bug in com_post_updater_og.py, fixed 2026-11-24).
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
WM=ogv4_sd3fm_epcode16_lift_s0; N=ogpost_epcode16_lift_s0; F=${WM}_dmt; DEV=cuda:0
pixi run python scripts/com_post_updater_og.py cache --code-run logdir/sd3fm/$WM --name $N --device $DEV \
  > logs/cache_$N.log 2>&1 || { say "$N cache failed"; exit 1; }
pixi run python scripts/swap_memory_key.py logdir/sd3fm/${WM}_frozen smt_z/$N $F > /dev/null
pixi run python scripts/probe_raw_memory_og.py smt_z/$N --episodes 0:500 > logs/probe_raw_${N}_train.log 2>&1
pixi run python scripts/probe_raw_memory_og.py smt_z/$N > logs/probe_raw_${N}_heldout.log 2>&1
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$F --device $DEV --batch 8 --first 0 --last 499 \
  --out figures/ogbar_recall_train > logs/axes_og_train_$F.log 2>&1
say "$F train recall: $(grep 'probes, running' logs/axes_og_train_$F.log | tail -1)"
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$F --device $DEV --batch 8 > logs/axes_og_$F.log 2>&1
say "$F held-out recall: $(grep 'probes, running' logs/axes_og_$F.log | tail -1)"
say done
