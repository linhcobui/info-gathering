#!/usr/bin/env bash
# Red-only drawercube v3 (2026-11-11): identical to scripts/drawercube_v3_pipeline.sh except
#   * configs/drawercube/train_v3red.yaml (cube_color: 0 -> every cube red; episode i paired with v3 episode i),
#   * everything runs on GPU 1 (RTX 3060 Ti): EGL rendering, the SD3 cache and training (GPU 0 is in use).
#   1. generate 5,000 episodes: 64 px store + 512 px mp4 per episode
#   2. check the store (60 sampled videos, 3 exact replays; colour/count check skipped: one colour)
#   3. SD3-VAE latent cache of the 64 px frames
#   4. launch the SD3 flow-matching world model with the dcv3_sd3fm_h8f16_s0 settings, 200k steps, detached.
# Every step is resumable; re-running the script continues where it stopped. Log: logs/drawercube_v3red_pipeline.log
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_EGL_DEVICE_ID=1
STORE=data/drawercube_v3red_train.zarr
CACHE=data/cache/drawercube_v3red_train_sd3_64px.zarr
RUN=dcv3red_sd3fm_h8f16_s0
say() { echo "[$(date '+%F %T')] $*"; }
complete() { pixi run python -c "import zarr,sys; g=zarr.open_group('$1',mode='r'); sys.exit(0 if g.attrs.get('complete') else 1)" 2>/dev/null; }

say "1. generate $STORE"
for attempt in 1 2 3; do
  if [ -d "$STORE" ] && complete "$STORE"; then break; fi
  resume=(); [ -d "$STORE" ] && resume=(--resume)
  pixi run python scripts/generate_drawercube.py --config configs/drawercube/train_v3red.yaml "${resume[@]}" \
    > "logs/drawercube_v3red_generate.$attempt.log" 2>&1 || say "generator exited with $? (attempt $attempt)"
done
complete "$STORE" || { say "FAILED: $STORE incomplete"; exit 1; }
say "store complete"

say "2. check the store"
pixi run python scripts/check_drawercube_v3.py "$STORE" --sample 60 --replay 3 > logs/drawercube_v3red_check.log 2>&1 \
  || { say "FAILED: store check (logs/drawercube_v3red_check.log)"; exit 1; }
say "check passed"

say "3. SD3 latent cache $CACHE"
for attempt in 1 2 3; do
  if [ -d "$CACHE" ] && complete "$CACHE"; then break; fi
  pixi run python scripts/cache_sd3_latents.py --zarr "$STORE" --device cuda:1 > "logs/cache_sd3_drawercube_v3red_train.$attempt.log" 2>&1 \
    || say "cache exited with $? (attempt $attempt)"
done
complete "$CACHE" || { say "FAILED: $CACHE incomplete"; exit 1; }
say "cache complete"

say "4. launch $RUN (200k steps)"
mkdir -p "logdir/sd3fm/$RUN"
resume=(); [ -f "logdir/sd3fm/$RUN/latest.pt" ] && resume=(--resume)
setsid nohup pixi run python scripts/train_sd3fm.py --run-name "$RUN" --cache "$CACHE" --holdout-last 500 \
  --steps 200000 --batch-size 128 --vram-limit-gb 6.5 --device cuda:1 --validate-every 4000 --video-every 5 \
  "${resume[@]}" >> "logdir/sd3fm/$RUN/train.log" 2>&1 < /dev/null &
say "launched $RUN, pid $!"
