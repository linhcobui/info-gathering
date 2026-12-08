#!/bin/bash
# v2 data (docs/GCBC_MEMORY_PLAN.md): 3,000 info-gathering expert episodes (seed 11) + SD3 cache.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
log() { echo "[$(date '+%F %T')] $*"; }
rm -rf data/ogbar_v5_search.zarr data/ogbar_v5_search_512px data/ogbar_v5_search_videos data/cache/ogbar_v5_search_sd3_64px.zarr
pixi run python scripts/generate_ogbar_search.py --n 3000 --workers 20 --videos 100 2>&1 | grep -vi warn | grep -E "^ep [0-9]*00:|done|FAIL|Error|Traceback"
log "store done"
pixi run python scripts/cache_sd3_latents.py --zarr data/ogbar_v5_search.zarr --device cuda:1 2>&1 | grep -vi warn | tail -3
log "cache done"
