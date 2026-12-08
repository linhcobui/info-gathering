#!/usr/bin/env bash
# T1 (2026-11-24, docs/OGBAR_B_OBJECTIVE.md): the v4 400-episode control with one change, the Oct gaussian run's uniformity:
# uniformity 0 (posterior 1.0 as in the control and Oct gaussian; actions normalised, user 2026-11-24); 25k steps.
# Everything else = ogv4k5_smt_reward_ep400_s0.
# Step-0 memorisation probe (scripts/probe_step0_og.py) + per-episode probe at 10k / 20k / 25k, as Oct gaussian
# (0.47 / 0.72 / 0.72). Pairs with the v3 uniformity-0.1 arm on the other machine (2x2: data x loss config).
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
R=ogv4k5_smt_reward_ep400_unif0_s0; D=logdir/smt_sd3/$R; mkdir -p logdir/smt_sd3/snaps
say "training $R"
pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $R --holdout-last 500 \
  --train-episodes 0:400 --coef-reward 1 --coef-unif 0 --coef-post 1 --steps 25000 --batch-size 128 \
  --grad-accum 2 --checkpoint-activations --vram-limit-gb 20 --device cuda:0 > logs/$R.log 2>&1 &
TP=$!
for S in 5000 10000 15000 20000; do
  until grep -q "\"step\": $S," $D/validation.jsonl 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 60; done
  sleep 60; cp $D/latest.pt logdir/smt_sd3/snaps/t1_$S.pt
  pixi run python scripts/probe_step0_og.py logdir/smt_sd3/snaps/t1_$S.pt > logs/probe_step0_t1_$S.log 2>&1
  pixi run python scripts/probe_com_episode_og.py logdir/smt_sd3/snaps/t1_$S.pt --device cuda:0 > logs/probe_ep_t1_$S.log 2>&1
  rm -f logdir/smt_sd3/snaps/t1_$S.pt; say "probed $S: $(grep -o 'spread.*' logs/probe_step0_t1_$S.log)"
done
wait $TP; say "trained (exit $?)"
pixi run python scripts/probe_step0_og.py $D/final.pt > logs/probe_step0_t1_25000.log 2>&1
pixi run python scripts/probe_com_episode_og.py $D/final.pt --device cuda:0 > logs/probe_ep_t1_25000.log 2>&1
say "probed 25000: $(grep -o 'spread.*' logs/probe_step0_t1_25000.log)"; say "all done"
