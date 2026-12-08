#!/bin/bash
# Re-run of the P_key-frames arm of scripts/og_turn_prefix_chain.sh (it crashed on a deleted event file; fixed in load_run).
cd "$(dirname "$0")/.."
export OGBAR_VER=v4 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
for tag in prefix prefix_frozen; do
  extra=""; [ $tag = prefix_frozen ] && extra="--freeze-b"
  for s in 0 1; do for sh in 0 50 100 150; do
    MUJOCO_EGL_DEVICE_ID=0 pixi run python scripts/gcbc_v2.py rollout --name t4bug_keyframes_s$s --shard $sh --episodes 50 \
      --videos $([ $tag = prefix ] && echo 3 || echo 0) --prefix --after-steps 2000 --tag $tag $extra --device cuda:0 \
      > logs/t4bug_keyframes_s$s.${tag}_s$sh.log 2>&1 &
  done; done; wait; log "keyframes $tag done"
done
