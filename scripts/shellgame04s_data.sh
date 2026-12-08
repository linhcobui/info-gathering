#!/usr/bin/env bash
# 2026-11-13: shell-game 0-4 store for the P_txt pipeline (configs/shellgame/train04s.yaml: 7,200 episodes of 0-4
# swaps, only 8 of the 81 four-swap sequences), then the 64 px PIL-BOX cache and the SD3 latent cache.
set -euo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
say "generate"
MUJOCO_GL=egl pixi run python scripts/generate_shellgame.py --split train --config configs/shellgame/train04s.yaml --out data/shellgame_train04s.zarr > logs/shellgame04s_generate.log 2>&1
say "64 px cache"
pixi run python scripts/preprocess_frames.py --zarr data/shellgame_train04s.zarr > logs/shellgame04s_cache64.log 2>&1
say "SD3 cache"
pixi run python scripts/cache_sd3_latents.py --zarr data/shellgame_train04s.zarr --device cuda:0 > logs/shellgame04s_sd3.log 2>&1
say "done"
