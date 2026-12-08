#!/bin/bash
# Accumulation ablation for the carried KL stage-11 z (user 2026-12-06): DMT updater variants on the same target
# smt_z/ogv5_gkl11_mu512 (512-d), 30k steps each, equal frames per step (stitch k -> batch 64/k sequences of k episodes):
#   cell residual | gru  x  state noise 0 | 0.3  x  stitch 1 | 3.
# Each run's metrics.json: CoM read-out (as before) + stitch4 accumulation test; then scripts/upd_runaway_eval.py on the
# long search episodes the policy uses.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
log() { echo "[$(date '+%F %T')] $*"; }
CA=data/cache/ogbar_v5_k5_sd3_64px.zarr
pick_gpu() {  # need_mb -> echo a GPU id with that much free (waits)
  while :; do
    for g in 0 1; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
      [ "$f" -gt "$1" ] && { echo $g; return; }; done
    sleep 60
  done
}
if ! pixi run python -c "import zarr,sys; sys.exit(0 if 'ogv5_gkl11_mu512' in zarr.open_group('$CA','r')['smt_z'] else 1)" 2>/dev/null; then
  g=$(pick_gpu 9000)
  pixi run python scripts/rate_bstar_from_ckpt.py --raw --cache $CA --ckpt logdir/smt_sd3/ogv5_ra_gkl_s0/stage_11.pt \
    --name ogv5_gkl11_mu512 --device cuda:$g > logs/ogv5_gkl11_mu512.target3.log 2>&1 || { log "TARGET FAILED"; exit 1; }
fi
log "target ready"
run() {  # name cell noise stitch
  local n=ogpost5_gkl11_$1_s0
  [ -f outputs/com_post/$n/metrics.json ] && { log "$n exists"; return; }
  local g=$(pick_gpu 6000)
  log "start $n on cuda:$g"
  pixi run python scripts/com_post_updater_og.py train --target-key smt_z/ogv5_gkl11_mu512 --name $n --steps 30000 \
    --batch $((64 / $4)) --cell $2 --state-noise $3 --stitch $4 --device cuda:$g > logs/$n.log 2>&1 || log "$n FAILED"
  log "done $n"
}
for spec in "res residual 0 1" "gru gru 0 1" "res_n residual 0.3 1" "gru_n gru 0.3 1" "res_s residual 0 3" "gru_s gru 0 3" \
            "res_ns residual 0.3 3" "gru_ns gru 0.3 3"; do
  run $spec & sleep 240
done
wait; log "all updaters done"
g=$(pick_gpu 6000)
pixi run python scripts/upd_runaway_eval.py --device cuda:$g > logs/upd_runaway_eval.log 2>&1; log "runaway eval done"
