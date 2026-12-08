#!/usr/bin/env bash
# RMBench, 50 released demos (user 2026-12-07): KL anneal + extra loss lam * gamma * I(Z; X_layout): the episode table
# layout (frame-0 table view), compared only between OTHER episodes at the same time step, against a permuted-layout
# baseline (layout mode of rmb_mem.XBank). Waits for a GPU with >= 3.5 GB free. Was: (head-camera table
# view, batch-bank Monte Carlo), same schedule as kl_s0 -> DMT on a stage subset -> probes -> conditional-rate test on
# the 20 fresh demos (kl_s0 vs klx_s0).   nohup bash scripts/rmb_klx_chain.sh > outputs/rmb_mem/klx_chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu() { while true; do for g in 0 1; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g); [ "$f" -ge 3500 ] && { echo cuda:$g; return; }; done; sleep 60; done; }
DEV=${DEV:-$(gpu)}; echo "[$(date +%T)] device $DEV"; R=klxl_s0; O=outputs/rmb_mem; C=data/rmbench/op50_dino
ST="m1 01 03 06 08 10 13 15"
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p $O/$R
pixi run python scripts/rmb_mem.py train --name $R --cache $C --init-from r0_s0 --anneal --xmi-coef 1 --xmi-mode layout --xmi-c 0.3 --xmi-bank 16384 --device $DEV \
  > $O/$R/train.log 2>&1 || { log "anneal FAILED"; exit 1; }
log "anneal done"
for s in $ST; do
  mkdir -p $O/$R/dmt_$s
  pixi run python scripts/rmb_dmt.py train --run $R --stage $s --device $DEV > $O/$R/dmt_$s/train.log 2>&1 || log "DMT $s FAILED"
done
log "DMT done"
pixi run python scripts/rmb_probe.py --run $R --stages $ST --device $DEV > $O/$R/probe.log 2>&1 || log "probe FAILED"
for r in $R; do
  pixi run python scripts/rmb_rate_test.py --run $r --stages $ST --device $DEV > $O/$r/rate_test_tab.log 2>&1 || log "rate $r FAILED"
  cp $O/$r/rate_test.json $O/$r/rate_test_tab.json
done
log "all done"
