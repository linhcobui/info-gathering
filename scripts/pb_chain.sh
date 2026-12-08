#!/usr/bin/env bash
# press_button memory pipeline (docs/PRESS_BUTTON.md): R0 -> calib -> KL anneal -> (test set ready) -> probes on every
# kept stage -> DMT (GRU, stitch 3) on a stage subset -> probes on the carried b.
#   nohup bash scripts/pb_chain.sh > outputs/pb_mem/chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEV=${DEV:-cuda:0}; O=outputs/pb_mem; R0=${R0:-pb_r0_s0}; R=${R:-pb_kl_s0}
ST=${ST:-"m1 01 03 05 06 07 08 09 10 12"}; DST=${DST:-"03 06 08"}
log() { echo "[$(date '+%F %T')] $*"; }
until [ -f $O/$R0/final.pt ]; do sleep 30; done
log "R0 done"
[ -f $O/$R0/calib.json ] || pixi run python scripts/pb_mem.py calib --name $R0 --device $DEV > $O/$R0/calib.log 2>&1 \
  || { log "calib FAILED"; exit 1; }
log "calib $(tail -1 $O/$R0/calib.log)"
mkdir -p $O/$R
pixi run python scripts/pb_mem.py train --name $R --init-from $R0 --anneal --device $DEV > $O/$R/train.log 2>&1 \
  || { log "anneal FAILED"; exit 1; }
log "anneal done"
# test set: 20 fresh demos from the two collectors
until [ "$(ls submodules/rmbench/data/pb_s4*/_tmp_collect_*/press_button/aloha_agilex/data/*.hdf5 2>/dev/null | wc -l)" -ge 20 ] \
   && [ "$(ls submodules/rmbench/data/pb_s4*/_tmp_collect_*/press_button/aloha_agilex/language_annotation.json 2>/dev/null | wc -l)" -ge 2 ]; do
  sleep 60; done
if [ ! -f data/rmbench/pbtest_dino/meta.json ]; then
  python3 scripts/pb_testset.py
  pixi run -e rmbench python scripts/cache_dino_rmbench.py --manifest data/rmbench/pbtest_manifest.json \
    --out data/rmbench/pbtest_dino --device $DEV > data/rmbench/pbtest_dino.log 2>&1 || { log "test cache FAILED"; exit 1; }
fi
log "test set cached"
pixi run python scripts/pb_probe.py --run $R --stages $ST --device $DEV > $O/$R/probe.log 2>&1 || log "probe FAILED"
log "probes done"
for s in $DST; do
  pixi run python scripts/pb_dmt.py --run $R --stage $s --device $DEV > $O/$R/dmt_$s.log 2>&1 || log "DMT $s FAILED"
  pixi run python scripts/pb_probe.py --run $R --dmt $s --device $DEV > $O/$R/probe_dmt_$s.log 2>&1 || log "probe dmt $s FAILED"
  log "DMT $s done"
done
log "all done"
