#!/usr/bin/env bash
# Carried-b pipeline on a given OGBar SMT (docs/OGBAR_B_OBJECTIVE.md): z cache -> bottleneck + min-I ramp -> DMT ->
# carried-b cache -> WM (P_ctx recipe, 200k x 128) -> recall evals (later probes / first probes / control).
# Usage: scripts/og_bpipe.sh SMT_RUN TAG DEVICE TRAIN_EPS [--no-wm]
set -uo pipefail
cd "$(dirname "$0")/.."
SMT=$1; TAG=$2; DEV=$3; TR=$4; NOWM=${5:-}
BN=og_b8_${TAG}; POST=ogpost_${TAG}_b8_s0; WM=ogv4_sd3fm_pb${TAG}_s0
say() { echo "[$(date '+%F %T')] $*"; }
say "z cache $SMT"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --cache data/cache/ogbar_v4_k5_sd3_64px.zarr \
  --device $DEV --overwrite > logs/cache_$SMT.log 2>&1 || { say "z cache failed"; exit 1; }
say "bottleneck + min I ($BN)"
pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --train-episodes $TR --device $DEV \
  > logs/com_bottleneck_$BN.log 2>&1 || { say "bottleneck failed"; exit 1; }
say "DMT ($POST)"
pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $POST --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes $TR --device $DEV > logs/$POST.log 2>&1 || { say "DMT failed"; exit 1; }
pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $POST --bottleneck outputs/com_bottleneck/$BN \
  --device $DEV > logs/cache_$POST.log 2>&1 || { say "b cache failed"; exit 1; }
[ "$NOWM" = "--no-wm" ] && { say "done (no WM)"; exit 0; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --memory-key smt_z/$POST \
  --run-name $WM --holdout-last 500 --batch-size 128 --steps 200000 --validate-every 4000 --device $DEV --vram-limit-gb 8 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
for args in "" "--probes first" "--control"; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $DEV $args \
    > logs/axes_og_${WM}_$(echo "x$args" | tr -dc 'a-z').log 2>&1; say "recall eval '$args' exit $?"
done
say done
