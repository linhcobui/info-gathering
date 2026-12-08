#!/usr/bin/env bash
# Eval v2 out to 10 swaps (5-10 never trained: training has 0-4) for the carried-b WM and the frozen-z WM it is compared
# with (docs/CARRIED_B.md). Usage: scripts/eval_5to10_chain.sh DEVICE WM [WM ...]
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=$1; shift
for WM in "$@"; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store v2 --max-swaps 10 \
    --device $DEV > logs/h4_${WM}_v2_n0-10.log 2>&1; echo "[$(date '+%F %T')] $WM eval v2 0-10 exit $?"
done
echo done
