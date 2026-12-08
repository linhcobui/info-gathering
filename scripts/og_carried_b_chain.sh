#!/usr/bin/env bash
# The carried-b recipe (docs/CARRIED_B.md: SMT z -> KL bottleneck -> min I(h; b) -> DMT -> frozen-memory WM) on the
# CoM bar, OGBar v4 at frameskip 5 for the memory, raw frames for the WM (user go 2026-11-21).
# Waits for SMT stage 1 (logdir/smt_sd3/ogv4k5_smt_reward_unif0p1_s0/final.pt), then:
#   z cache (k5) -> bottleneck + min-I ramp (and the no-I control) -> DMT x2 -> cache carried b (k5 + raw)
#   -> WM ogv4_sd3fm_pbinfomog_s0 (recipe of ogv4_sd3fm_h8f16_s0: 200k x 128, held-out last 500) -> recall evals.
# Usage: scripts/og_carried_b_chain.sh DEVICE
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
SMT=ogv4k5_smt_reward_unif0p1_s0
WM=ogv4_sd3fm_pbinfomog_s0
say() { echo "[$(date '+%F %T')] $*"; }
while [ ! -f logdir/smt_sd3/$SMT/final.pt ] || pgrep -f "run-name $SMT" > /dev/null; do sleep 60; done
say "SMT done; caching z"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --cache data/cache/ogbar_v4_k5_sd3_64px.zarr \
  --device $DEV --overwrite > logs/cache_$SMT.log 2>&1 || { say "z cache failed"; exit 1; }
say "bottleneck + min I"
pixi run python scripts/com_bottleneck_og.py --name og_b8_infomog --device $DEV > logs/com_bottleneck_og_b8_infomog.log 2>&1 \
  || { say "bottleneck failed"; exit 1; }
say "DMT"
pixi run python scripts/com_post_updater_og.py train --name ogpost_infomog_b8_s0 --bottleneck outputs/com_bottleneck/og_b8_infomog \
  --device $DEV > logs/ogpost_infomog_b8_s0.log 2>&1 || { say "DMT failed"; exit 1; }
pixi run python scripts/com_post_updater_og.py cache --name ogpost_infomog_b8_s0 --device $DEV \
  > logs/cache_ogpost_infomog_b8_s0.log 2>&1 || { say "b cache failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --memory-key smt_z/ogpost_infomog_b8_s0 \
  --run-name $WM --holdout-last 500 --batch-size 128 --steps 200000 --validate-every 4000 --device $DEV --vram-limit-gb 8 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
for args in "" "--probes first" "--control"; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $DEV $args \
    > logs/axes_og_${WM}_$(echo "x$args" | tr -dc 'a-z').log 2>&1; say "recall eval '$args' exit $?"
done
say done
