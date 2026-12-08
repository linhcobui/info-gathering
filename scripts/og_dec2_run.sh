#!/usr/bin/env bash
# Run C (docs/OGBAR_B_OBJECTIVE.md): 400-episode SMT with an October-sized decoder (depth 2), full frame inputs, no
# leak, 3060 Ti. Then memory gain + per-episode c probe.
cd "$(dirname "$0")/.."
R=ogv4k5_smt_reward_ep400_dec2_s0
pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $R --holdout-last 500 \
  --train-episodes 0:400 --coef-reward 1 --coef-unif 0.1 --steps 12000 --batch-size 128 --decoder-depth 2 \
  --grad-accum 4 --checkpoint-activations --vram-limit-gb 7.5 --device cuda:1 > logs/$R.log 2>&1
pixi run python scripts/smt_memory_gain_og.py logdir/smt_sd3/$R/final.pt --device cuda:1 > logs/memgain_ep400_dec2.log 2>&1
pixi run python scripts/probe_com_episode_og.py logdir/smt_sd3/$R/final.pt --device cuda:1 > logs/probe_ep_ep400_dec2.log 2>&1
echo "[$(date '+%F %T')] C done"
