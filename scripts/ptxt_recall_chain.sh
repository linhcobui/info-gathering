#!/usr/bin/env bash
# 2026-11-12 night: recall eval (drawer contents at reopening, held-out 4500-4999) for the P_txt runs.
#  1. now: the stopped box-raw-log run at ~76k steps (latest.pt EMA), an interim data point
#  2. when dcv3red_sd3fm_ptxt_s0 finishes: final_ema.pt, main eval + positive control (16 frames before first_open)
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
say "eval boxraw_stopped (latest.pt, ~76k)"
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/dcv3red_sd3fm_ptxt_boxraw_stopped \
  --checkpoint latest.pt --events outputs/event_memory/g1_v3red/student/box_500_100k/events_all_k1_G0.npz \
  > logs/recall_ptxt_boxraw.log 2>&1; say "exit $?"
until [ -f logdir/sd3fm/dcv3red_sd3fm_ptxt_s0/final_ema.pt ]; do
  grep -q "training exited" logs/ptxt_overnight.log && [ ! -f logdir/sd3fm/dcv3red_sd3fm_ptxt_s0/final_ema.pt ] && { say "training ended without final_ema.pt"; exit 1; }
  sleep 60
done
say "eval dcv3red_sd3fm_ptxt_s0"
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/dcv3red_sd3fm_ptxt_s0 > logs/recall_ptxt.log 2>&1; say "exit $?"
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/dcv3red_sd3fm_ptxt_s0 --control 16 > logs/recall_ptxt_control.log 2>&1; say "control exit $?"
say "done"
