#!/usr/bin/env bash
# Full-context SD3 flow WM on drawercube v3red (all cubes red), 3060 Ti, under 8 GB (user, 2026-11-12).
# Same model / objective / 200k steps as dcv3red_sd3fm_h8f16_s0; context = the whole real past (block mask), temporal
# RoPE with QK norm before RoPE (relative positions only). Batch refitted for ~the same wall time as the 8-frame run
# (7.9 h; user, 2026-11-12): 32 chunks x 16 = 512 target frames per step from 1 episode (8-frame run: 2,048 from 128
# windows). Smoke: 5.3 steps/s (~10.5 h), 7.9 GB peak reserved. Resume: re-run with --resume appended.
# (The first attempt, dcv3red_sd3fm_full_s0 = 2,048 targets from 4 episodes, ~26 h, was stopped at ~6k steps.)
set -euo pipefail
cd "$(dirname "$0")/.."
name=dcv3red_sd3fm_full_c32_s0
mkdir -p "logdir/sd3fm/$name"
setsid nohup pixi run python scripts/train_sd3fm_full.py --run-name "$name" --steps 200000 \
  --cache data/cache/drawercube_v3red_train_sd3_64px.zarr --holdout-last 500 --episodes-per-step 1 --chunks-per-step 32 \
  --device cuda:1 --vram-limit-gb 7.5 "$@" >> "logdir/sd3fm/$name/train.log" 2>&1 < /dev/null &
echo "launched $name (pid $!)"
