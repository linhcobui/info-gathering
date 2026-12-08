#!/usr/bin/env bash
# Carried b with min I(H;Z), batch-mixture estimator (the shell-game recipe that worked: sg04s_sd3fm_pbinfomix_s0,
# docs/CARRIED_B.md), on the OGBar SMT that finally holds c on training episodes: A4 =
# ogv4k5_smt_reward_ep400_unif0_fpd128l2k8_s0 (FramePool input, decoder d128 2 layers, K 8; 400 training episodes)
# (user go 2026-11-25). z cache (k5) -> bottleneck b (d 8) through A4's frozen decoder + min I ramp (--penalty mix,
# ramp watched on 2,048 fixed anchors of TRAINING episodes 0-399) -> DMT carried updater on episodes 0-399 -> cache
# carried b (k5 + raw) -> WM with the frozen carried b through AdaLN (recipe of ogv4_sd3fm_pbinfomog_s0: 200k x 128,
# trains on 0-4499) -> tilt-recall evals: seen 0-249 (inside A4's training set), seen_b 250-499 and held-out 4500-4999.
set -uo pipefail
cd "$(dirname "$0")/.."
SMT=ogv4k5_smt_reward_ep400_unif0_fpd128l2k8_s0
BN=og_a4_b8_infomix; UPD=ogpost_a4_infomix_b8_s0; WM=ogv4_sd3fm_pa4infomix_s0
S=cuda:1; G=cuda:0                                   # small stages + evals on the 3060 Ti, the WM on the 4090
say() { echo "[$(date '+%F %T')] $*"; }
say "caching A4 z"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --cache data/cache/ogbar_v4_k5_sd3_64px.zarr \
  --device $S --overwrite > logs/cache_$SMT.log 2>&1 || { say "z cache failed"; exit 1; }
say "bottleneck + min I (mix)"
pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --penalty mix --train-episodes 0:400 \
  --monitor-episodes 0:400 --device $S > logs/com_bottleneck_$BN.log 2>&1 || { say "bottleneck failed"; exit 1; }
say "DMT"
pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:400 --device $S > logs/$UPD.log 2>&1 || { say "DMT failed"; exit 1; }
pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:400 --device $S > logs/cache_$UPD.log 2>&1 || { say "b cache failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --memory-key smt_z/$UPD \
  --run-name $WM --holdout-last 500 --batch-size 128 --steps 200000 --validate-every 4000 --device $G --vram-limit-gb 8 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $S --batch 8 --first 0 --last 249 \
  --out figures/ogbar_recall/seen > logs/axes_og_seen_$WM.log 2>&1; say "seen eval exit $?"
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $S --batch 8 --first 250 --last 499 \
  --out figures/ogbar_recall/seen_b > logs/axes_og_seen_b_$WM.log 2>&1; say "seen_b eval exit $?"
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $S --batch 8 \
  > logs/axes_og_$WM.log 2>&1; say "held-out eval exit $?"
say done
