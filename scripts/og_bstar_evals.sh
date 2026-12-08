#!/usr/bin/env bash
# "Target only" tilt-recall evals on OGBar (2026-11-24): the WMs read the TARGET b* instead of the DMT-carried b.
#   min-I: ogv4_sd3fm_pbinfomog_s0 fed b* = mu(h(z)) of og_b8_infomog (scripts/cache_bstar_og.py) -> *_bstar
#   codes: the EC WM with its own episode codes (ogv4_sd3fm_epcode16_lift_s0_frozen); seen only (held-out codes untrained)
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
ev() {  # RUN OUT FIRST LAST TAG
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$1 --device cuda:0 --batch 8 --first $3 --last $4 \
    --out $2 > logs/axes_og_$5_$1.log 2>&1; say "$5 $1 exit $?"
}
( R=ogv4_sd3fm_pbinfomog_s0_bstar
  ev $R figures/ogbar_recall 4500 4999 heldout; ev $R figures/ogbar_recall/seen 0 249 seen
  ev $R figures/ogbar_recall/seen_b 250 499 seen_b ) &
( R=ogv4_sd3fm_epcode16_lift_s0_frozen
  ev $R figures/ogbar_recall/seen 0 249 seen; ev $R figures/ogbar_recall/seen_b 250 499 seen_b ) &
wait; say done
