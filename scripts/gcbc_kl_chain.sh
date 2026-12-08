#!/bin/bash
# GCBC v2 with the carried KL-anneal z (stage 11 of ogv5_ra_gkl_s0, 1.4 nats, 512-d, DMT updater
# outputs/com_post/ogpost5_gkl11_mu512_s0) as the memory, same recipe / 200 bars / 1500 steps as v2_dmt_s{0,1} (8-d b).
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
UPD=outputs/com_post/ogpost5_gkl11_mu512_s0/updater.pt
run() {  # seed gpu
  local s=$1 g=$2 n=v2_kl11_s$1
  grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null || \
    pixi run python scripts/gcbc_v2.py train --mem dmt --name $n --seed $s --updater $UPD --device cuda:$g > logs/$n.train.log 2>&1 \
    || { log "$n TRAIN FAILED"; return; }
  log "$n trained"
  for sh in 0 100; do
    MUJOCO_EGL_DEVICE_ID=$g pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 100 --videos 3 \
      --device cuda:$g > logs/$n.test_s$sh.log 2>&1 &
  done; wait; log "$n tested"
}
( run 0 1 ) & ( run 1 0 ) & wait; log "done"
