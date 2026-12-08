#!/usr/bin/env bash
# Launch the two SD3-FM runs (3-cup, drawercube) on the 4090, detached. Logs: logdir/sd3fm/<run>/train.log
# batch 128 (user, 2026-11-09), ~5 GB each: the shared 4090 also carries another user's ~10 GB job.
set -euo pipefail
cd "$(dirname "$0")/.."
common=(--epochs 10 --batch-size 128 --vram-limit-gb 6.5 --device cuda:0)
run() {  # name, extra args...
  local name=$1; shift
  mkdir -p "logdir/sd3fm/$name"
  setsid nohup pixi run python scripts/train_sd3fm.py --run-name "$name" "${common[@]}" "$@" \
    > "logdir/sd3fm/$name/train.log" 2>&1 < /dev/null &
}
run sg3_sd3fm_h8f16_s0 --cache data/cache/shellgame_train_sd3_64px.zarr --validate-every 1000 --video-every 4
run dc_sd3fm_h8f16_s0 --cache data/cache/drawercube_train_sd3_64px.zarr --holdout-last 500 --validate-every 4000 --video-every 5
