#!/usr/bin/env bash
# Full-context SD3 flow world models (scripts/train_sd3fm_full.py), 250k steps (user, 2026-11-10), both on the 4090.
# Logs: logdir/sd3fm/<run>/train.log. Resume: re-run with --resume appended.
set -euo pipefail
cd "$(dirname "$0")/.."
run() {  # name, extra args...
  local name=$1; shift
  mkdir -p "logdir/sd3fm/$name"
  CUDA_VISIBLE_DEVICES=0 setsid nohup pixi run python scripts/train_sd3fm_full.py --run-name "$name" --steps 250000 \
    "$@" > "logdir/sd3fm/$name/train.log" 2>&1 < /dev/null &
}
run dc_sd3fm_full_s0 --cache data/cache/drawercube_train_sd3_64px.zarr --holdout-last 500 --episodes-per-step 4 \
  --vram-limit-gb 11
run sg3_sd3fm_full_s0 --cache data/cache/shellgame_train_sd3_64px.zarr --episodes-per-step 0 --vram-limit-gb 9
