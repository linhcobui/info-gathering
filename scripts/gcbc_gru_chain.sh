#!/bin/bash
# After the accumulation ablation (outputs/com_post/upd_runaway_eval.md; winner GRU cell + stitched 3-episode DMT):
# (1) GCBC v2 with the carried KL stage-11 z from ogpost5_gkl11_gru_s_s0, 2 seeds; (2) the 8-d b updater retrained with the
# same recipe (ogpost5_a4rr_infomix_b8_grus_s0), then GCBC v2 with it, 2 seeds. Same recipe / 200 bars / 1500 steps as v2.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
gcbc() {  # name updater seed gpu
  local n=$1
  grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null || \
    pixi run python scripts/gcbc_v2.py train --mem dmt --name $n --seed $3 --updater $2 --device cuda:$4 > logs/$n.train.log 2>&1 \
    || { log "$n TRAIN FAILED"; return; }
  log "$n trained"
  for sh in 0 50 100 150; do
    MUJOCO_EGL_DEVICE_ID=$4 pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 50 --videos 2 \
      --device cuda:$4 > logs/$n.test_s$sh.log 2>&1 &
  done; wait; log "$n tested"
}
U1=outputs/com_post/ogpost5_gkl11_gru_s_s0/updater.pt
( gcbc v2_kl11gru_s0 $U1 0 0 ) &
( gcbc v2_kl11gru_s1 $U1 1 1 ) &
B=ogpost5_a4rr_infomix_b8_grus_s0
[ -f outputs/com_post/$B/metrics.json ] || pixi run python scripts/com_post_updater_og.py train --bottleneck outputs/com_bottleneck/og5_a4rr_b8_infomix \
  --smt ogv5k5_smt_reward_unif0_fpd128l2k8_s0 --name $B --steps 30000 --batch 21 --cell gru --stitch 3 --device cuda:0 > logs/$B.log 2>&1
log "$B updater done"
wait
( gcbc v2_dmtgru_s0 outputs/com_post/$B/updater.pt 0 0 ) &
( gcbc v2_dmtgru_s1 outputs/com_post/$B/updater.pt 1 1 ) &
wait; log "done"
