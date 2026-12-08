#!/bin/bash
# Scripted-prefix turn test (user 2026-12-05): the expert does the first probe + the 180 deg spin, the memory (b /
# P_key-frames) records it, the trained one-tone turn policies (outputs/gcbc/t4bug_*, no retraining, user) act from the
# release on (2000 steps). 4 shards x 50 per run, both seeds on GPU 0. 200 bars x 4 arms x 2 seeds; then controls (dmt b frozen at t = 0, key-frames empty log).
cd "$(dirname "$0")/.."
export OGBAR_VER=v4 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
arm() {  # seed gpu
  local s=$1 g=$2
  for m in dmt keyframes none priv; do
    n=t4bug_${m}_s$s
    for sh in 0 50 100 150; do
      MUJOCO_EGL_DEVICE_ID=$g pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 50 --videos 3 \
        --prefix --after-steps 2000 --tag prefix --device cuda:$g > logs/$n.prefix_s$sh.log 2>&1 &
    done; wait; log "$n prefix tested"
  done
  for m in dmt keyframes; do
    n=t4bug_${m}_s$s
    for sh in 0 50 100 150; do
      MUJOCO_EGL_DEVICE_ID=$g pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 50 --videos 0 \
        --prefix --after-steps 2000 --freeze-b --tag prefix_frozen --device cuda:$g > logs/$n.prefix_frozen_s$sh.log 2>&1 &
    done; wait; log "$n prefix control done"
  done
}
( arm 0 0 ) & sleep 30; ( arm 1 0 ) & wait   # GPU 1 (3060 Ti) is full with other jobs; log "done"
