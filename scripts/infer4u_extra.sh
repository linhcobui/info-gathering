#!/usr/bin/env bash
# Rebalance of infer4u_chain.sh (the 3060 Ti is ~4x slower): phist and pbpost run as a second queue on the 4090.
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%H:%M:%S)] $*"; }
for r in sg04s_sd3fm_phist_s0 sg04s_sd3fm_pbpost_s0; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint final_ema.pt \
    --store infer4u --max-swaps 4 --device cuda:0 > logs/infer4u_$r.log 2>&1; say "eval $r (gpu 0b) exit $?"
done
say done
