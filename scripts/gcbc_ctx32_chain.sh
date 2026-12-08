#!/bin/bash
# Context-window baseline for the v5 insert task (user 2026-12-07): GCBC v2, NO memory (b = 0), policy sees the last
# 32 k5 frames (x_t-155, x_t-150, .., x_t) instead of 2. Same recipe as every v2 arm: 40k steps, 2 seeds, 200 bars,
# 1500 steps, 4 shards x 50. Measured: ~2.2 h training per seed on the 4090 (200 s / 1k steps), rollouts ~10 s / 300 steps.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
run() {  # seed gpu
  local n=v2_ctx32_s$1
  grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null || \
    pixi run python scripts/gcbc_v2.py train --mem none --hist 32 --name $n --seed $1 --device cuda:$2 > logs/$n.train.log 2>&1 \
    || { log "$n TRAIN FAILED"; return; }
  log "$n trained"
  for sh in 0 50 100 150; do
    MUJOCO_EGL_DEVICE_ID=$2 pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 50 --videos 2 \
      --device cuda:$2 > logs/$n.test_s$sh.log 2>&1 &
  done; wait; log "$n tested"
}
run 0 0; run 1 0
pixi run python scripts/gcbc_v2_report.py > logs/gcbc_v2_report.log 2>&1 && log "report written"
