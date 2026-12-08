#!/usr/bin/env bash
# RMBench memory chain (docs/RMBENCH_OBSERVE_METHOD.md §3-6): wait for R0 -> calibrate -> KL anneal (cuda:0) ->
# DMT every saved stage (cuda:1 as stages appear; cuda:0 joins after the anneal) -> rule-B select -> probes.
#   nohup bash scripts/rmb_chain.sh > outputs/rmb_mem/chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R0=${R0:-r0_s0}; KL=${KL:-kl_s0}; O=outputs/rmb_mem
DARGS=${DARGS:-}   # data args for calib/anneal, e.g. "--cache data/rmbench/op200_dino --t-max 170"
STAGES="m1 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15"
log() { echo "[$(date '+%F %T')] $*"; }

while [ ! -f $O/$R0/final.pt ] || pgrep -f "rmb_mem.py train --name $R0" >/dev/null; do sleep 60; done
log "R0 done"; grep '"val"' $O/$R0/train.log | tail -1
[ -f $O/$R0/calib.json ] || pixi run python scripts/rmb_mem.py calib --name $R0 $DARGS --device cuda:0 > $O/$R0/calib.log 2>&1
log "calib: $(python3 -c "import json;d=json.load(open('$O/$R0/calib.json'));print({k:d[k] for k in ('sigma0','beta0','D','D_dec','KL_at_sigma0')})")"

mkdir -p $O/$KL
pixi run python scripts/rmb_mem.py train --name $KL --init-from $R0 --anneal $DARGS --device cuda:0 > $O/$KL/train.log 2>&1 &
ANNEAL=$!
log "anneal started pid $ANNEAL"

dmt_worker() {  # $1 device, $2 stage order
  local dev=$1; shift
  for s in "$@"; do
    while [ ! -f $O/$KL/stage_$s.pt ]; do
      kill -0 $ANNEAL 2>/dev/null || { [ -f $O/$KL/stage_$s.pt ] || return; }
      sleep 60
    done
    sleep 20
    mkdir $O/$KL/dmt_$s 2>/dev/null || continue           # claimed by the other worker
    log "DMT stage $s on $dev"
    pixi run python scripts/rmb_dmt.py train --run $KL --stage $s --device $dev > $O/$KL/dmt_$s/train.log 2>&1 \
      || log "DMT stage $s FAILED (see $O/$KL/dmt_$s/train.log)"
  done
}
dmt_worker cuda:1 $STAGES &
W1=$!
wait $ANNEAL; log "anneal exit $?"
dmt_worker cuda:0 $(echo $STAGES | tr ' ' '\n' | tac) &
W0=$!
wait $W1 $W0
log "DMT done"
pixi run python scripts/rmb_dmt.py select --run $KL > $O/$KL/select.log 2>&1
PICK=$(python3 -c "import json;print(json.load(open('$O/$KL/select.json'))['pick'])")
log "rule B pick: $PICK"
[ "$PICK" = "None" ] && PICK=m1
pixi run python scripts/rmb_probe.py --run $KL --stages m1 $PICK 15 --device cuda:0 > $O/$KL/probe.log 2>&1
grep -v Warn $O/$KL/probe.log | tail -32
log "chain done"
