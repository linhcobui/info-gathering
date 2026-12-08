#!/bin/bash
# Relaunch of the GRU arms of scripts/og_upd_ablate.sh (they failed on a device bug in the scale init, fixed), then the
# runaway eval over all variants once every updater is done.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
log() { echo "[$(date '+%F %T')] $*"; }
pick_gpu() { while :; do for g in 0 1; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
  [ "$f" -gt "$1" ] && { echo $g; return; }; done; sleep 60; done; }
run() {
  local n=ogpost5_gkl11_$1_s0
  [ -f outputs/com_post/$n/metrics.json ] && return
  local g=$(pick_gpu 5000); log "start $n on cuda:$g"
  pixi run python scripts/com_post_updater_og.py train --target-key smt_z/ogv5_gkl11_mu512 --name $n --steps 30000 \
    --batch $((64 / $4)) --cell $2 --state-noise $3 --stitch $4 --device cuda:$g > logs/$n.log 2>&1 || log "$n FAILED"
  log "done $n"
}
for spec in "gru gru 0 1" "gru_n gru 0.3 1" "gru_s gru 0 3"; do run $spec & sleep 240; done
wait
until [ $(ls outputs/com_post/ogpost5_gkl11_{res,gru,res_n,gru_n,res_s,gru_s,res_ns,gru_ns}_s0/metrics.json 2>/dev/null | wc -l) -ge 8 ] \
  || ! pgrep -f "com_post_updater_og.py train --target-key smt_z/ogv5_gkl11" > /dev/null; do sleep 120; done
g=$(pick_gpu 5000)
pixi run python scripts/upd_runaway_eval.py --device cuda:$g > logs/upd_runaway_eval.log 2>&1; log "runaway eval done"
