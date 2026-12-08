#!/usr/bin/env bash
# As smtft_sg04s_chain.sh but starting from the P_z->history SMT (user go 2026-11-18): start from the P_z->history SMT
# (sg04s_smt_hist_unif0p1_s0), train its teacher (+ posterior) together with a new MemoryAdaLNWM from scratch, 60k x 128
# windows (4 x 32 by gradient accumulation, so the uniformity term sees 32 anchors per chunk), then the three evals.
# Usage: scripts/smtft_sg04s_chain.sh posterior|teacher DEVICE [wait-for-log]
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=$1; DEV=${2:-cuda:0}; WAIT=${3:-}
say() { echo "[$(date '+%F %T')] $*"; }
WM=sg04s_sd3fm_phist_ft_${MODE}_s0
if [ -n "$WAIT" ]; then
  say "waiting for $WAIT to finish"
  until grep -qE "\] (done|.*failed)" "$WAIT"; do sleep 60; done
fi
say "train $WM on $DEV"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr \
  --smt-finetune logdir/smt_sd3/sg04s_smt_hist_unif0p1_s0 --smt-memory $MODE --coef-post 1.0 --coef-unif 0.1 \
  --run-name $WM --batch-size 128 --grad-accum 4 --steps 60000 --validate-every 4000 --device $DEV \
  > logs/$WM.log 2>&1 || { say "train failed"; exit 1; }
for st in v2 lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
