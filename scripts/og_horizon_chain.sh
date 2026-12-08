#!/usr/bin/env bash
# After the A/B chain (4090 free), two runs side by side on the 4090, 12k x 128 (docs/OGBAR_B_OBJECTIVE.md):
#   D1 ogv4k5_smt_reward_ep400_h16_s0   400 episodes, decoder horizon 16 k5 steps (80 raw frames)
#   B2 ogv4k5_smt_reward_leak_s0        DIAGNOSTIC: c leaked into the actions, ALL 4,500 training episodes (~3 passes,
#                                        so the decoder can't memorise episodes): is c worth anything to the SMT loss
#                                        when it is free? (B on 400 episodes was confounded by decoder memorisation)
# Probes on each when done.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
until grep -q "all done" logs/og_leak_pool_chain.log; do sleep 60; done
BASE="--cache data/cache/ogbar_v4_k5_sd3_64px.zarr --holdout-last 500 --coef-reward 1 --coef-unif 0.1 \
  --steps 12000 --batch-size 128 --grad-accum 2 --checkpoint-activations --vram-limit-gb 11 --device cuda:0"
post() { pixi run python scripts/smt_memory_gain_og.py $1 --device cuda:0 > logs/memgain_$2.log 2>&1
         pixi run python scripts/probe_com_episode_og.py $1 --device cuda:0 > logs/probe_ep_$2.log 2>&1; }
run() {  # $1 run name, $2 tag, rest = extra args
  local R=$1 T=$2; shift 2
  pixi run python scripts/train_smt_sd3.py $BASE --run-name $R "$@" > logs/$R.log 2>&1
  say "$R trained (exit $?)"; post logdir/smt_sd3/$R/final.pt $T; say "$R probed"
}
run ogv4k5_smt_reward_ep400_h16_s0 ep400_h16 --train-episodes 0:400 --dec-horizon 16 &
sleep 120
run ogv4k5_smt_reward_leak_s0 leak4500 --action-key action_leak26 &
wait; say "all done"
