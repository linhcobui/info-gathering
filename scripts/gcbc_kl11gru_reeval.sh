#!/bin/bash
# Re-evals for GCBC v2 with the carried KL stage-11 z (GRU + 3-episode DMT updater, ogpost5_gkl11_gru_s_s0), queued after
# scripts/gcbc_gru_chain.sh logs "v2_kl11gru_s{0,1} tested": frozen-z control rollouts (z frozen at t = 0; same 200 bars,
# 4 shards x 50), the sufficiency probe of the carried memory, then the GCBC v2 report.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
for s in 0 1; do until grep -q "v2_kl11gru_s$s tested" logs/gcbc_gru_chain.log; do sleep 120; done; done
log "both seeds tested"
for s in 0 1; do
  for sh in 0 50 100 150; do
    MUJOCO_EGL_DEVICE_ID=$s pixi run python scripts/gcbc_v2.py rollout --name v2_kl11gru_s$s --shard $sh --episodes 50 \
      --videos 0 --freeze-b --tag frozen --device cuda:$s > logs/v2_kl11gru_s$s.frozen_s$sh.log 2>&1 &
  done
done; wait; log "frozen controls done"
pixi run python scripts/gcbc_suff_probe.py --mem kl11gru=outputs/com_post/ogpost5_gkl11_gru_s_s0/updater.pt \
  --mem dmt=outputs/com_post/ogpost5_a4rr_infomix_b8_s0/updater.pt --out outputs/gcbc/suff_probe_kl11gru.json \
  > logs/suff_probe_kl11gru.log 2>&1 || log "SUFF PROBE FAILED"
pixi run python scripts/gcbc_v2_report.py > logs/gcbc_v2_report.log 2>&1 || log "REPORT FAILED"
log "done"
