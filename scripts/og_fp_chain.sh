#!/usr/bin/env bash
# FramePool decoder input on v4 (2026-11-24, after the Oct v3_400_gaussian comparison): T1's setup (400 episodes,
# uniformity 0, posterior 1.0, normalised actions, 25k x 128) with the decoder's frame input = one FramePool token
# (8 heads over the 64 SD3 latent cells). Two arms in parallel on the 4090:
#   FP   decoder only (teacher keeps the full latent)       ogv4k5_smt_reward_ep400_unif0_fp_s0
#   FPS  shared pool (as Oct): not run (user 2026-11-24: FP only)
# At 5k / 10k / 15k / 20k / 25k: step-0 probe, per-episode probe, memory gain on training anchors.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
arm() {  # NAME EXTRA
  R=ogv4k5_smt_reward_ep400_unif0_$1_s0; D=logdir/smt_sd3/$R; mkdir -p logdir/smt_sd3/snaps
  pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $R --holdout-last 500 \
    --train-episodes 0:400 --coef-reward 1 --coef-unif 0 --coef-post 1 --dec-frame framepool $2 --steps 25000 \
    --batch-size 128 --grad-accum 2 --checkpoint-activations --vram-limit-gb 20 --device cuda:0 > logs/$R.log 2>&1 &
  TP=$!
  for S in 5000 10000 15000 20000 25000; do
    until grep -q "\"step\": $S," $D/validation.jsonl 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 60; done
    [ $S = 25000 ] && { wait $TP; C=$D/final.pt; } || { sleep 60; C=logdir/smt_sd3/snaps/$1_$S.pt; cp $D/latest.pt $C; }
    pixi run python scripts/probe_step0_og.py $C > logs/probe_step0_$1_$S.log 2>&1
    pixi run python scripts/probe_com_episode_og.py $C --device cuda:0 > logs/probe_ep_$1_$S.log 2>&1
    pixi run python scripts/smt_memory_gain_og.py $C --device cuda:0 --anchors 256 > logs/memgain_$1_$S.log 2>&1
    [ $S = 25000 ] || rm -f $C; say "$1 probed $S: $(grep -o 'spread.*' logs/probe_step0_$1_$S.log)"
  done
}
arm fp "" &
wait; say "all done"
