#!/usr/bin/env bash
# RELAUNCH of B2 only, alone on the 4090 (OOMed twice: 7 GB cap, then 9 GB cap in the step-1000 validation diagnostics; now cap 20 GB, grad-accum 4). 2026-11-25 (user go) after A4 (d128 2L K8) worked: B1 = d64 2 layers K 8 (smaller still), B2 = d128 2 layers K 16 (longer blind horizon). Gaussian-sized decoders (2026-11-24, plan from the other session, user go): FP setup (400 training episodes,
# uniformity 0, posterior 1.0, FramePool decoder input, teacher reads the full latent, 25k x 128) with the future head
# decoupled from z's width: z_t (1 x 512) -> Linear -> M = 8 tokens at width dec_d.
#   A1 d256 4 layers K 1 (5.7 M head) | A2 d256 4 layers K 8 (7.6 M) | A4 d128 2 layers K 8 (2.5 M)
# Goal: z overfits c on TRAINING episodes, the decoder doesn't. Probes on training episodes 0-399 only:
#   probe_steps_og.py (ridge R2 of c_view from z at model step 0 and 100; gaussian 0.47 / 0.82 at 10k, 0.72 / 0.85 at 20k)
#   smt_memory_gain_og.py (train row: decoder MSE with another training episode's z minus with its own)
#   decodability_og.py --heldout '' at 10k and 25k (rows by probes seen, incl. >= 2 probes)
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
arm() {  # name dec_d dec_mem K depth
  local N=$1 R=ogv4k5_smt_reward_ep400_unif0_$1_s0; local D=logdir/smt_sd3/$R
  say "training $R"
  pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $R --holdout-last 500 \
    --train-episodes 0:400 --coef-reward 1 --coef-unif 0 --coef-post 1 --dec-frame framepool --dec-d $2 --dec-mem $3 \
    --dec-chunk $4 --decoder-depth $5 --steps 25000 --batch-size 128 --grad-accum 4 --checkpoint-activations \
    --vram-limit-gb 20 --device cuda:0 > logs/$R.log 2>&1 &
  local TP=$!
  for S in 5000 10000 15000 20000 25000; do
    until grep -q "\"step\": $S," $D/validation.jsonl 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 60; done
    local C
    if [ $S = 25000 ]; then wait $TP; C=$D/final.pt; else sleep 60; C=logdir/smt_sd3/snaps/${N}_$S.pt; cp $D/latest.pt $C; fi
    [ -f $C ] || { say "$N: no checkpoint at $S (training died?)"; break; }
    pixi run python scripts/probe_steps_og.py $C --steps 0 100 > logs/probe_steps_${N}_$S.log 2>&1
    pixi run python scripts/smt_memory_gain_og.py $C --device cuda:0 --anchors 256 > logs/memgain_${N}_$S.log 2>&1
    if [ $S = 10000 ] || [ $S = 25000 ]; then
      pixi run python scripts/decodability_og.py $C --heldout '' > logs/decod_${N}_$S.log 2>&1; fi
    [ $S = 25000 ] || rm -f $C
    say "$N probed $S: $(grep -o 'model step.*' logs/probe_steps_${N}_$S.log | tr '\n' ' ')"
  done
}
mkdir -p logdir/smt_sd3/snaps
arm fpd128l2k16 128 8 16 2 &
wait
say "all done"
