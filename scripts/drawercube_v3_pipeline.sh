#!/usr/bin/env bash
# Overnight pipeline for the one-drawer drawercube (env v3), 2026-11-11:
#   1. generate 5,000 episodes (configs/drawercube/train_v3.yaml): 64 px store + 512 px mp4 per episode
#   2. check the store (scripts/check_drawercube_v3.py: 60 sampled videos, 3 exact replays, colour/count independence)
#   3. SD3-VAE latent cache of the 64 px frames (scripts/cache_sd3_latents.py)
#   4. launch the SD3 flow-matching world model with the dc_sd3fm_h8f16_s0 settings (n_history 8, H 16, x-pred,
#      diffusion forcing, batch 128, holdout last 500) for 200k steps: run dcv3_sd3fm_h8f16_s0, detached.
# Every step is resumable; re-running the script continues where it stopped. Log: logs/drawercube_v3_pipeline.log
set -euo pipefail
cd "$(dirname "$0")/.."
STORE=data/drawercube_v3_train.zarr
CACHE=data/cache/drawercube_v3_train_sd3_64px.zarr
RUN=dcv3_sd3fm_h8f16_s0
say() { echo "[$(date '+%F %T')] $*"; }
complete() { pixi run python -c "import zarr,sys; g=zarr.open_group('$1',mode='r'); sys.exit(0 if g.attrs.get('complete') else 1)" 2>/dev/null; }

say "1. generate $STORE"
for attempt in 1 2 3; do
  if [ -d "$STORE" ] && complete "$STORE"; then break; fi
  resume=(); [ -d "$STORE" ] && resume=(--resume)
  pixi run python scripts/generate_drawercube.py --config configs/drawercube/train_v3.yaml "${resume[@]}" \
    > "logs/drawercube_v3_generate.$attempt.log" 2>&1 || say "generator exited with $? (attempt $attempt)"
done
complete "$STORE" || { say "FAILED: $STORE incomplete"; exit 1; }
say "store complete"

say "2. check the store"
pixi run python scripts/check_drawercube_v3.py "$STORE" --sample 60 --replay 3 > logs/drawercube_v3_check.log 2>&1 \
  || { say "FAILED: store check (logs/drawercube_v3_check.log)"; exit 1; }
say "check passed"

say "3. SD3 latent cache $CACHE"
for attempt in 1 2 3; do
  if [ -d "$CACHE" ] && complete "$CACHE"; then break; fi
  pixi run python scripts/cache_sd3_latents.py --zarr "$STORE" > "logs/cache_sd3_drawercube_v3_train.$attempt.log" 2>&1 \
    || say "cache exited with $? (attempt $attempt)"
done
complete "$CACHE" || { say "FAILED: $CACHE incomplete"; exit 1; }
say "cache complete"

say "4. launch $RUN (200k steps)"
mkdir -p "logdir/sd3fm/$RUN"
resume=(); [ -f "logdir/sd3fm/$RUN/latest.pt" ] && resume=(--resume)
setsid nohup pixi run python scripts/train_sd3fm.py --run-name "$RUN" --cache "$CACHE" --holdout-last 500 \
  --steps 200000 --batch-size 128 --vram-limit-gb 6.5 --device cuda:0 --validate-every 4000 --video-every 5 \
  "${resume[@]}" >> "logdir/sd3fm/$RUN/train.log" 2>&1 < /dev/null &
say "launched $RUN, pid $!"
