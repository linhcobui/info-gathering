#!/usr/bin/env bash
# FP-K4 (2026-11-24, user: K = 4): FP (T1 + FramePool decoder input; 400 episodes, uniformity 0, posterior 1.0, 25k x 128) with
# --dec-chunk 4: each decoder output predicts the next 4 k5 steps (20 raw frames; the flow-matching WM predicts
# 16) from real frames <= x_{t+j} and actions a_{t+j..t+j+3}. Probes as og_fp_chain.sh.
# Watch: train decoder / repeat-x_{t+j} ratio (Oct gaussian 0.60), train-vs-held-out gap (gaussian 1.18x), memory gain
# on training anchors, step-0 probe.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
until grep -q "all done" logs/og_fp_chain.log; do sleep 60; done
N=fpk4; R=ogv4k5_smt_reward_ep400_unif0_${N}_s0; D=logdir/smt_sd3/$R; mkdir -p logdir/smt_sd3/snaps
say "training $R"
pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $R --holdout-last 500 \
  --train-episodes 0:400 --coef-reward 1 --coef-unif 0 --coef-post 1 --dec-frame framepool --dec-chunk 4 --steps 25000 \
  --batch-size 128 --grad-accum 2 --checkpoint-activations --vram-limit-gb 20 --device cuda:0 > logs/$R.log 2>&1 &
TP=$!
for S in 5000 10000 15000 20000 25000; do
  until grep -q "\"step\": $S," $D/validation.jsonl 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 60; done
  if [ $S = 25000 ]; then wait $TP; C=$D/final.pt; else sleep 60; C=logdir/smt_sd3/snaps/${N}_$S.pt; cp $D/latest.pt $C; fi
  pixi run python scripts/probe_step0_og.py $C > logs/probe_step0_${N}_$S.log 2>&1
  pixi run python scripts/probe_com_episode_og.py $C --device cuda:0 > logs/probe_ep_${N}_$S.log 2>&1
  pixi run python scripts/smt_memory_gain_og.py $C --device cuda:0 --anchors 256 > logs/memgain_${N}_$S.log 2>&1
  [ $S = 25000 ] || rm -f $C; say "$N probed $S: $(grep -o 'spread.*' logs/probe_step0_${N}_$S.log)"
done
say "all done"
