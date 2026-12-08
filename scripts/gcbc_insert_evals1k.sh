#!/bin/bash
# Remaining insert-fine-tune evals at 1000 steps (user 2026-12-04: evals no longer than the training episodes).
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
log() { echo "[$(date '+%F %T')] $*"; }
ev() {  # name ckpt device
  pixi run python scripts/gcbc_og.py rollout --name $1 --ckpt $2 --start slot --goal-from insert --tag slot1k_${2%.pt} \
     --episodes 30 --max-steps 1000 --videos 30 --device $3 2>&1 | grep seat_rate | sed "s/^/$1 $2 /"
}
log "start"
pids=(); for c in 03000 08000 10000; do ev gcbc_b_ins policy_$c.pt cuda:0 & pids+=($!); sleep 5; done; wait "${pids[@]}"
log "b evals done"
until [ -f outputs/gcbc/gcbc_nob_ins/policy_10000.pt ]; do sleep 30; done; sleep 30
pids=(); for c in 02000 06000 10000; do ev gcbc_nob_ins policy_$c.pt cuda:0 & pids+=($!); sleep 5; done; wait "${pids[@]}"
log "done"
