#!/usr/bin/env bash
# Full-data version of the A4 carried-b pipeline (user 2026-11-25: "same amount of data as the key frames"; method and
# parameters my choice). The earlier run (og_a4_carried_b_chain.sh) had b carrying c on 400 of the WM's 4,500 episodes,
# so the WM learned to mostly ignore b (seen 39 % within 5 deg vs P_key-frames 70 %). Here every stage sees 0-4499:
#   SMT  A4 recipe (FramePool decoder input, future head d128 x 2 layers, z -> 8 tokens, K 8 steps blind, uniformity 0,
#        posterior 1.0, reward head, batch 128) on episodes 0-4499, 40k steps (~11 passes over the anchors vs ~40 for
#        the 400-episode A4; more episodes push z toward inferring c from probes rather than per-episode memorisation)
#        probes at 10/20/30/40k on training episodes 0-399 (step 0 / step 100 ridge R2, memory gain)
#   z cache -> bottleneck b (d 8) + min I(H;Z) batch-mixture ramp (shell game's best), ramp watched on fixed TRAINING
#        anchors of 0-4499 -> DMT carried updater on 0-4499 -> carried b cache
#   WM   P_key-frames' data and recipe: 0-4499, 200k x 128, frozen carried b through AdaLN
#   evals seen 0-249 / 250-499 + held-out 4500-4999, then the temporal-recall plot.
set -uo pipefail
cd "$(dirname "$0")/.."
SMT=ogv4k5_smt_reward_unif0_fpd128l2k8_s0
BN=og_a4full_b8_infomix; UPD=ogpost_a4full_infomix_b8_s0; WM=ogv4_sd3fm_pa4fullinfomix_s0
G=cuda:0; S=cuda:1
K5=data/cache/ogbar_v4_k5_sd3_64px.zarr
say() { echo "[$(date '+%F %T')] $*"; }
D=logdir/smt_sd3/$SMT; mkdir -p logdir/smt_sd3/snaps
say "SMT $SMT"
pixi run python scripts/train_smt_sd3.py --cache $K5 --run-name $SMT --holdout-last 500 --coef-reward 1 --coef-unif 0 \
  --coef-post 1 --dec-frame framepool --dec-d 128 --dec-mem 8 --dec-chunk 8 --decoder-depth 2 --steps 40000 \
  --batch-size 128 --grad-accum 4 --checkpoint-activations --vram-limit-gb 12 --device $G > logs/$SMT.log 2>&1 &
TP=$!
for ST in 10000 20000 30000 40000; do
  until grep -q "\"step\": $ST," $D/validation.jsonl 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 60; done
  if [ $ST = 40000 ]; then wait $TP; C=$D/final.pt; else sleep 60; C=logdir/smt_sd3/snaps/a4full_$ST.pt; cp $D/latest.pt $C; fi
  [ -f $C ] || { say "SMT died before $ST"; exit 1; }
  pixi run python scripts/probe_steps_og.py $C --steps 0 100 > logs/probe_steps_a4full_$ST.log 2>&1
  pixi run python scripts/smt_memory_gain_og.py $C --device $S --anchors 256 > logs/memgain_a4full_$ST.log 2>&1
  [ $ST = 40000 ] || rm -f $C
  say "SMT probed $ST: $(grep -o 'model step.*' logs/probe_steps_a4full_$ST.log | tr '\n' ' ')"
done
say "caching z"
pixi run python scripts/cache_smt_memory.py --run $D --cache $K5 --device $G --overwrite > logs/cache_$SMT.log 2>&1 \
  || { say "z cache failed"; exit 1; }
say "bottleneck + min I (mix)"
pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --penalty mix --train-episodes 0:4500 \
  --monitor-episodes 0:4500 --device $G > logs/com_bottleneck_$BN.log 2>&1 || { say "bottleneck failed"; exit 1; }
say "DMT"
pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:4500 --device $G > logs/$UPD.log 2>&1 || { say "DMT failed"; exit 1; }
pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:4500 --device $G > logs/cache_$UPD.log 2>&1 || { say "b cache failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --memory-key smt_z/$UPD \
  --run-name $WM --holdout-last 500 --batch-size 128 --steps 200000 --validate-every 4000 --device $G --vram-limit-gb 8 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $S --batch 8 --first 0 --last 249 \
  --out figures/ogbar_recall/seen > logs/axes_og_seen_$WM.log 2>&1; say "seen eval exit $?"
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $S --batch 8 --first 250 --last 499 \
  --out figures/ogbar_recall/seen_b > logs/axes_og_seen_b_$WM.log 2>&1; say "seen_b eval exit $?"
pixi run python scripts/plot_exp1_recall.py --exp rec_og_a4full --envs og --og-which seen > logs/plot_rec_og_a4full.log 2>&1
say "plot exit $?"
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $S --batch 8 \
  > logs/axes_og_$WM.log 2>&1; say "held-out eval exit $?"
pixi run python scripts/plot_exp1_recall.py --exp rec_og_a4full --envs og > logs/plot_rec_og_a4full_heldout.log 2>&1
say done
