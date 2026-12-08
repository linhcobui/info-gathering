#!/bin/bash
# One-tone rotation test (user 2026-12-05), after the store generation (scripts/generate_ogbar_turn.py --n 3000):
# SD3 cache -> v4 event writer labels -> GCBC arms dmt b (v4 frozen DMT updater ogpost_a4full_infomix_b8_s0) /
# P_key-frames / none / priv (world-frame CoM) x 2 seeds, 40k steps -> 200 test bars each (3000-step cap; success =
# inserted with the bar's ends swapped w.r.t. the start) -> controls (dmt b frozen at t = 0, key-frames empty log).
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
export OGBAR_VER=v4 MUJOCO_GL=egl
ST=data/ogbar_v4_turn.zarr; CA=data/cache/ogbar_v4_turn_sd3_64px.zarr; UPD=outputs/com_post/ogpost_a4full_infomix_b8_s0/updater.pt
until [ -f $ST/.zattrs ] && grep -q complete $ST/.zattrs; do sleep 120; done; log "store done"
free0() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0; }
if [ ! -f $CA/.zattrs ] || ! grep -q complete $CA/.zattrs; then
  until [ $(free0) -gt 6000 ]; do sleep 60; done
  pixi run python scripts/cache_sd3_latents.py --zarr $ST --device cuda:0 --encode-batch 128 > logs/og_turn_cache.log 2>&1 || { log "CACHE FAILED"; exit 1; }
fi
log "cache done"
pixi run python scripts/event_memory_student.py --dataset ogv4 label --tag box_500_100k --cache $CA --device cuda:0 > logs/og_turn_events.log 2>&1 || { log "EVENTS FAILED"; exit 1; }
log "events done"
arm() {  # seed device
  local s=$1 d=$2 gpu=${2#cuda:}
  for m in dmt keyframes none priv; do
    n=t4_${m}_s$s
    if ! grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null; then
      pixi run python scripts/gcbc_v2.py train --mem $m --name $n --seed $s --store $ST --cache $CA --updater $UPD --device $d \
        > logs/$n.train.log 2>&1 || { log "$n TRAIN FAILED"; continue; }
    fi
    log "$n trained"
  done
  for m in dmt keyframes none priv; do
    n=t4_${m}_s$s
    for sh in 0 100; do
      MUJOCO_EGL_DEVICE_ID=$gpu pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 100 --videos 5 \
        --max-steps 3000 --device $d > logs/$n.test_s$sh.log 2>&1 &
    done
    wait; log "$n tested"
  done
  for m in dmt keyframes; do
    n=t4_${m}_s$s
    for sh in 0 100; do
      MUJOCO_EGL_DEVICE_ID=$gpu pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 100 --videos 0 \
        --max-steps 3000 --freeze-b --tag frozen --device $d > logs/$n.frozen_s$sh.log 2>&1 &
    done
    wait; log "$n control done"
  done
}
( arm 0 cuda:0 ) & sleep 60
( arm 1 cuda:1 ) &
wait
log "done"
