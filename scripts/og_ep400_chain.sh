#!/usr/bin/env bash
# 400-episode OGBar SMT (many passes per episode, like the Oct v3 run that memorised c on training episodes;
# user 2026-11-22). Starts on the 3060 Ti; when the 4090 frees (tilt-weighted run done), moves there with --resume.
# Then caches z and probes it on training and held-out episodes.
cd "$(dirname "$0")/.."
R=ogv4k5_smt_reward_ep400_s0; W=ogv4k5_smt_reward_tiltw10_s0
say() { echo "[$(date '+%F %T')] $*"; }
ARGS="--cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $R --holdout-last 500 --train-episodes 0:400 --coef-reward 1 \
  --coef-unif 0.1 --steps 20000 --batch-size 128"
pixi run python scripts/train_smt_sd3.py $ARGS --grad-accum 4 --checkpoint-activations --vram-limit-gb 7.5 --device cuda:1 \
  > logs/$R.log 2>&1 &
TP=$!
say "started on 3060 Ti (pid $TP)"
while [ ! -f logdir/smt_sd3/$W/final.pt ] && kill -0 $TP 2>/dev/null; do sleep 60; done
if kill -0 $TP 2>/dev/null; then
  sleep 600                                   # let the weighted run's z cache + probe start first
  pkill -P $TP 2>/dev/null; kill $TP 2>/dev/null; wait $TP 2>/dev/null; sleep 20
  say "moving to the 4090 (resume)"
  pixi run python scripts/train_smt_sd3.py $ARGS --resume --device cuda:0 --vram-limit-gb 18 >> logs/$R.log 2>&1
fi
say "training done"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$R --cache data/cache/ogbar_v4_k5_sd3_64px.zarr \
  --device cuda:0 --overwrite > logs/cache_$R.log 2>&1
say "z cached"
