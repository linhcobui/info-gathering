#!/usr/bin/env bash
# A3 (2026-11-24, user: "go A3 last"): A2 (d256, 4 layers, M 8, K 8, FramePool input, 400 training episodes, uniformity 0,
# posterior 1.0) with a 4x bigger decoder target: SD3 latents of 128 px frames (16 x 16 x 16 = 4,096 numbers; FramePool
# over the 256 cells). Cache data/cache/ogbar_v4_k5_sd3_128px_ep400.zarr (scripts/build_ogbar_k5_cache_128px.py):
# store episodes 0-399 then 4900-4999 (the trainer's monitoring only, --holdout-last 100).
# Starts after scripts/og_dec_chain.sh (A2) and og_dec_chain_a1a4.sh (A1, A4) are done. Probes on training episodes 0-399 only, as that chain.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
CA=data/cache/ogbar_v4_k5_sd3_128px_ep400.zarr
until grep -q "all done" logs/og_dec_chain.log && grep -q "all done" logs/og_dec_chain_a1a4.log; do sleep 120; done
N=fpd256k8_128px; R=ogv4k5_smt_reward_ep400_unif0_${N}_s0; D=logdir/smt_sd3/$R
say "training $R"
pixi run python scripts/train_smt_sd3.py --cache $CA --run-name $R --holdout-last 100 \
  --train-episodes 0:400 --coef-reward 1 --coef-unif 0 --coef-post 1 --dec-frame framepool --dec-d 256 --dec-mem 8 \
  --dec-chunk 8 --decoder-depth 4 --steps 25000 --batch-size 128 --grad-accum 8 --checkpoint-activations \
  --device cuda:0 > logs/$R.log 2>&1 &
TP=$!
for S in 5000 10000 15000 20000 25000; do
  until grep -q "\"step\": $S," $D/validation.jsonl 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 60; done
  if [ $S = 25000 ]; then wait $TP; C=$D/final.pt; else sleep 60; C=logdir/smt_sd3/snaps/${N}_$S.pt; cp $D/latest.pt $C; fi
  [ -f $C ] || { say "$N: no checkpoint at $S (training died?)"; break; }
  pixi run python scripts/probe_steps_og.py $C --steps 0 100 --cache $CA > logs/probe_steps_${N}_$S.log 2>&1
  pixi run python scripts/smt_memory_gain_og.py $C --device cuda:0 --anchors 256 > logs/memgain_${N}_$S.log 2>&1
  if [ $S = 10000 ] || [ $S = 25000 ]; then
    pixi run python scripts/decodability_og.py $C --heldout '' --cache $CA > logs/decod_${N}_$S.log 2>&1; fi
  [ $S = 25000 ] || rm -f $C
  say "$N probed $S: $(grep -o 'model step.*' logs/probe_steps_${N}_$S.log | tr '\n' ' ')"
done
say "all done"
