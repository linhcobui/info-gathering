#!/bin/bash
# GCBC v2 baseline P_key-frames (user 2026-12-05: "try key-frames method and use that as conditioning for the policy"):
# memory = the OGBar event writer's log up to t-1 (student box_500_100k, as the OGBar P_key-frames WM; run zero-shot on
# the v5 search store) -> event-class + key-frame tokens -> bidirectional encoder -> 512-d z, trained with the policy.
# Same data, batches, steps, test bars and scores as scripts/gcbc_v2_chain.sh. Then the empty-log control (--freeze-b).
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
run() {  # seed device
  local n=v2_keyframes_s$1 gpu=${2#cuda:}
  if ! grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null; then
    pixi run python scripts/gcbc_v2.py train --mem keyframes --seed $1 --device $2 > logs/$n.train.log 2>&1 || { log "$n TRAIN FAILED"; return; }
  fi
  log "$n trained"
  for sh in 0 100; do
    MUJOCO_EGL_DEVICE_ID=$gpu pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 100 --videos 5 \
      --device $2 > logs/$n.test_s$sh.log 2>&1 &
  done
  wait; log "$n tested"
  for sh in 0 100; do
    MUJOCO_EGL_DEVICE_ID=$gpu pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 100 --videos 0 \
      --freeze-b --tag frozen --device $2 > logs/$n.frozen_s$sh.log 2>&1 &
  done
  wait; log "$n control done"
}
( run 0 cuda:0 ) & sleep 30
( run 1 cuda:1 ) &
wait
pixi run python scripts/gcbc_v2_report.py 2>&1 | grep -vi warn > /dev/null
log "done"
