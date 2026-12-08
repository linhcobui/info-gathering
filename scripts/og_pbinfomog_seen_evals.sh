#!/usr/bin/env bash
# Seen (training episodes 0-249 / 250-499) tilt-recall evals for the OGBar min-I carried-b WM, as scripts/axes_evals_seen2.sh
# does for the other models (2026-11-24, for the OGBar generalisation figure).
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
r=ogv4_sd3fm_pbinfomog_s0
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device cuda:1 --batch 8 --first 0 --last 249 \
  --out figures/ogbar_recall/seen > logs/axes_og_seen_$r.log 2>&1; say "og seen $r exit $?"
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device cuda:1 --batch 8 --first 250 --last 499 \
  --out figures/ogbar_recall/seen_b > logs/axes_og_seen_b_$r.log 2>&1; say "og seen_b $r exit $?"
say done
