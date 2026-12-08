#!/usr/bin/env bash
# Oct OGBar-SMT memorised c_view on its 400 training episodes at checkpoint step 25k (r 0.85, CV R² 0.72); our 400-episode
# runs stopped at 10-12k. Resume the 400-episode control (ogv4k5_smt_reward_ep400_s0, paused at 10k, constant LR) to 30k
# and probe z (per-episode ridge, step 0 / mid / last, c / c_view / |c|; memory gain) at 15k, 20k, 25k, 30k.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
R=ogv4k5_smt_reward_ep400_s0; D=logdir/smt_sd3/$R; mkdir -p logdir/smt_sd3/snaps
pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $R --holdout-last 500 \
  --train-episodes 0:400 --coef-reward 1 --coef-unif 0.1 --steps 30000 --batch-size 128 --grad-accum 2 \
  --checkpoint-activations --vram-limit-gb 11 --device cuda:0 --resume >> logs/$R.log 2>&1 &
TP=$!
say "resumed (pid $TP)"
for S in 15000 20000 25000; do
  until grep -q "\"step\": $S," $D/validation.jsonl || ! kill -0 $TP 2>/dev/null; do sleep 60; done
  sleep 60; cp $D/latest.pt logdir/smt_sd3/snaps/ep400_$S.pt
  pixi run python scripts/smt_memory_gain_og.py logdir/smt_sd3/snaps/ep400_$S.pt --device cuda:0 --anchors 256 > logs/memgain_ep400_$S.log 2>&1
  pixi run python scripts/probe_com_episode_og.py logdir/smt_sd3/snaps/ep400_$S.pt --device cuda:0 > logs/probe_ep_ep400_$S.log 2>&1
  rm -f logdir/smt_sd3/snaps/ep400_$S.pt; say "probed $S"
done
wait $TP; say "trained (exit $?)"
pixi run python scripts/smt_memory_gain_og.py $D/final.pt --device cuda:0 > logs/memgain_ep400_30000.log 2>&1
pixi run python scripts/probe_com_episode_og.py $D/final.pt --device cuda:0 > logs/probe_ep_ep400_30000.log 2>&1
say "all done"
