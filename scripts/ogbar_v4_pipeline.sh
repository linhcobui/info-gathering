#!/usr/bin/env bash
# OGBar v4 (user 2026-11-13): CoM-bar play data in the cube-drawer v3 format (configs/data/ogbar_v4.yaml):
#   1. generate 5,000 episodes: 64 px store data/ogbar_v4_train.zarr (rgb = 8x8 box mean of a 512 px render) + one
#      512 px mp4 per episode in data/ogbar_v4_train_512px/; leak-free slide-ins (probe estimate only), p_pair 0.3
#   2. SD3-VAE latent cache of the 64 px frames (posterior mean): data/cache/ogbar_v4_train_sd3_64px.zarr
# Re-running continues: an incomplete store is appended to (--append), a finished step is skipped.
# Test store (200 eps, 24 workers): 2 min; 51/200 episodes with a slide-in (12 seated); no privileged CoM in any action.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/data/ogbar_v4.yaml
STORE=data/ogbar_v4_train.zarr
CACHE=data/cache/ogbar_v4_train_sd3_64px.zarr
N=5000
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-1}
say() { echo "[$(date '+%F %T')] $*"; }
n_done() { pixi run python -c "import zarr; print(len(zarr.open_group('$1',mode='r')['episode_ends']))" 2>/dev/null || echo 0; }
complete() { pixi run python -c "import zarr,sys; g=zarr.open_group('$1',mode='r'); sys.exit(0 if g.attrs.get('complete') else 1)" 2>/dev/null; }

say "1. generate $STORE"
for attempt in 1 2 3; do
  if [ -d "$STORE" ] && complete "$STORE"; then break; fi
  if [ -d "$STORE" ]; then
    have=$(n_done "$STORE"); left=$((N - have)); say "resume: $have done, $left left"
    [ "$left" -gt 0 ] || break
    pixi run python scripts/generate_ogbar.py --config $CFG --n $left --append > "logs/ogbar_v4_generate.$attempt.log" 2>&1 \
      || say "generator exited with $? (attempt $attempt)"
  else
    pixi run python scripts/generate_ogbar.py --config $CFG --n $N > "logs/ogbar_v4_generate.$attempt.log" 2>&1 \
      || say "generator exited with $? (attempt $attempt)"
  fi
done
complete "$STORE" || { say "FAILED: $STORE incomplete ($(n_done $STORE) episodes)"; exit 1; }
say "store complete: $(n_done $STORE) episodes"

say "2. SD3 latent cache $CACHE"
for attempt in 1 2 3; do
  if [ -d "$CACHE" ] && complete "$CACHE"; then break; fi
  pixi run python scripts/cache_sd3_latents.py --zarr "$STORE" --device ${CACHE_DEVICE:-cuda:1} > "logs/cache_sd3_ogbar_v4_train.$attempt.log" 2>&1 \
    || say "cache exited with $? (attempt $attempt)"
done
complete "$CACHE" || { say "FAILED: $CACHE incomplete"; exit 1; }
say "cache complete"
