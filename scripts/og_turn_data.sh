#!/bin/bash
# One-tone rotation test data (user 2026-12-05): 3000 turn-expert demos on v4 (scripts/generate_ogbar_turn.py), SD3 cache,
# then the v4 event writer (student box_500_100k, native to v4) labels the store for P_key-frames.
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
export OGBAR_VER=v4 MUJOCO_GL=egl
if [ ! -f data/ogbar_v4_turn.zarr/.zattrs ] || ! grep -q complete data/ogbar_v4_turn.zarr/.zattrs; then
  MUJOCO_EGL_DEVICE_ID=1 pixi run python scripts/generate_ogbar_turn.py --n 3000 --workers 24 --videos 30 > logs/og_turn_gen.log 2>&1 || { log "GEN FAILED"; exit 1; }
fi
log "store done"
pixi run python scripts/cache_sd3_latents.py --zarr data/ogbar_v4_turn.zarr --device cuda:1 --encode-batch 32 > logs/og_turn_cache.log 2>&1 || { log "CACHE FAILED"; exit 1; }
log "cache done"
pixi run python scripts/event_memory_student.py --dataset ogv4 label --tag box_500_100k --cache data/cache/ogbar_v4_turn_sd3_64px.zarr --device cuda:1 > logs/og_turn_events.log 2>&1 || { log "EVENTS FAILED"; exit 1; }
log "done"
