#!/usr/bin/env bash
# Re-run of the EC-code (true episode code) seen evals that hit OOM next to the b* evals (2026-11-24); sequential.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
until grep -q "\] done" logs/og_bstar_evals.log; do sleep 30; done
R=ogv4_sd3fm_epcode16_lift_s0_frozen
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$R --device cuda:0 --batch 8 --first 0 --last 249 \
  --out figures/ogbar_recall/seen > logs/axes_og_seen_$R.log 2>&1; say "seen $R exit $?"
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$R --device cuda:0 --batch 8 --first 250 --last 499 \
  --out figures/ogbar_recall/seen_b > logs/axes_og_seen_b_$R.log 2>&1; say "seen_b $R exit $?"
say done
