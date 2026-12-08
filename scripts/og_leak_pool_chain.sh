#!/usr/bin/env bash
# Why did the Oct OGBar-SMT z memorise c on training episodes but the v4 one doesn't (user go 2026-11-22)?
# Pauses the 400-episode control (ogv4k5_smt_reward_ep400_s0) at its step-10k checkpoint (resumable), then trains on the
# same 400 episodes, 12k x 128, both on the 4090:
#   A ogv4k5_smt_reward_ep400_pool2_s0   decoder frame INPUTS average-pooled to 2 x 2 per channel (targets full)
#   B ogv4k5_smt_reward_ep400_leak_s0    DIAGNOSTIC: Oct-style CoM leak in the actions (scripts/add_com_leak_og.py)
# Then memory gain (train vs held-out) and the per-episode c probe (step 0 / mid / last) on each, and on the control.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
C=ogv4k5_smt_reward_ep400_s0
until grep -q '"step": 10000' logdir/smt_sd3/$C/validation.jsonl 2>/dev/null; do sleep 20; done
sleep 30                                                  # checkpoint written after validation
kill 127911 2>/dev/null; kill 139499 139453 2>/dev/null; sleep 30
say "control paused at step 10k"
mkdir -p logdir/smt_sd3/ep400_snap; cp logdir/smt_sd3/$C/latest.pt logdir/smt_sd3/ep400_snap/step10000.pt
BASE="--cache data/cache/ogbar_v4_k5_sd3_64px.zarr --holdout-last 500 --train-episodes 0:400 --coef-reward 1 --coef-unif 0.1 \
  --steps 12000 --batch-size 128 --grad-accum 2 --checkpoint-activations --vram-limit-gb 11 --device cuda:0"
post() {   # $1 = checkpoint, $2 = tag
  pixi run python scripts/smt_memory_gain_og.py $1 --device cuda:1 > logs/memgain_$2.log 2>&1
  pixi run python scripts/probe_com_episode_og.py $1 --device cuda:1 > logs/probe_ep_$2.log 2>&1
}
post logdir/smt_sd3/ep400_snap/step10000.pt ep400_10k &
pixi run python scripts/train_smt_sd3.py $BASE --run-name ogv4k5_smt_reward_ep400_pool2_s0 --dec-frame pool2 \
  > logs/ogv4k5_smt_reward_ep400_pool2_s0.log 2>&1 &
PA=$!
sleep 120
pixi run python scripts/train_smt_sd3.py $BASE --run-name ogv4k5_smt_reward_ep400_leak_s0 --action-key action_leak26 \
  > logs/ogv4k5_smt_reward_ep400_leak_s0.log 2>&1 &
PB=$!
say "A (pool2) pid $PA, B (leak) pid $PB"
wait $PA; say "A done"; post logdir/smt_sd3/ogv4k5_smt_reward_ep400_pool2_s0/final.pt ep400_pool2
wait $PB; say "B done"; post logdir/smt_sd3/ogv4k5_smt_reward_ep400_leak_s0/final.pt ep400_leak
say "all done"
