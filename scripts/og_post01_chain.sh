#!/usr/bin/env bash
# October's posterior weight (0.1) on the 400-episode control recipe (user go 2026-11-23): ogv4k5_smt_reward_ep400_post0p1_s0,
# identical to ogv4k5_smt_reward_ep400_s0 except --coef-post 0.1, 30k steps, probed on its training episodes at 10k,
# 20k, 25k, 30k (memory gain; per-episode ridge c / c_view / |c| at step 0 / mid / last). 4090, after FT2.
# Also: FT2's tilt recall eval on training episodes 0-499 (3060 Ti, after the other training-episode evals).
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
R2=ogv4_sd3fm_preward_ft_posterior_lift_s0
(
  until grep -q "done\|failed" logs/og_ft2_only.log && grep -q "all done" logs/og_train_evals.log; do sleep 60; done
  pixi run python scripts/export_smtft_og.py logdir/sd3fm/$R2 --episodes 0:500 --device cuda:1 > logs/export_ft2_train.log 2>&1
  pixi run python scripts/probe_raw_memory_og.py smt_z/$R2 --episodes 0:500 > logs/probe_raw_ft2_train.log 2>&1
  pixi run python scripts/probe_raw_memory_og.py smt_z/$R2 > logs/probe_raw_ft2_heldout.log 2>&1
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/${R2}_frozen --device cuda:1 --batch 8 --first 0 --last 499 \
    --out figures/ogbar_recall_train > logs/axes_og_train_${R2}_frozen.log 2>&1
  say "FT2 train eval: $(grep 'probes, running' logs/axes_og_train_${R2}_frozen.log | tail -1)"
) &
R=ogv4k5_smt_reward_ep400_post0p1_s0; D=logdir/smt_sd3/$R; mkdir -p logdir/smt_sd3/snaps
until grep -q "done\|failed" logs/og_ft2_only.log; do sleep 60; done
say "training $R"
pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $R --holdout-last 500 \
  --train-episodes 0:400 --coef-reward 1 --coef-unif 0.1 --coef-post 0.1 --steps 30000 --batch-size 128 --grad-accum 2 \
  --checkpoint-activations --vram-limit-gb 11 --device cuda:0 > logs/$R.log 2>&1 &
TP=$!
for S in 10000 20000 25000; do
  until grep -q "\"step\": $S," $D/validation.jsonl 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 60; done
  sleep 60; cp $D/latest.pt logdir/smt_sd3/snaps/post01_$S.pt
  pixi run python scripts/smt_memory_gain_og.py logdir/smt_sd3/snaps/post01_$S.pt --device cuda:0 --anchors 256 > logs/memgain_post01_$S.log 2>&1
  pixi run python scripts/probe_com_episode_og.py logdir/smt_sd3/snaps/post01_$S.pt --device cuda:0 > logs/probe_ep_post01_$S.log 2>&1
  rm -f logdir/smt_sd3/snaps/post01_$S.pt; say "probed $S"
done
wait $TP; say "trained (exit $?)"
pixi run python scripts/smt_memory_gain_og.py $D/final.pt --device cuda:0 > logs/memgain_post01_30000.log 2>&1
pixi run python scripts/probe_com_episode_og.py $D/final.pt --device cuda:0 > logs/probe_ep_post01_30000.log 2>&1
wait; say "all done"
