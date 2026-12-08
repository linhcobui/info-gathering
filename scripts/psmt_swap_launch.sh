#!/usr/bin/env bash
# 2026-11-17 (user): wait for the P_key-frames control on the 4090 to finish, then P_SMT stage 1 (shell game 0-4) on
# the 4090 and the control/fine-tune recall evals on the 3060 Ti.
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
CT=logdir/sd3fm/dcv3red_sd3fm_pkeyframes_cont50k_s0
while pgrep -f "run-name dcv3red_sd3fm_pkeyframes_cont50k_s0" > /dev/null; do sleep 30; done
say "control process gone; final_ema.pt: $(ls $CT/final_ema.pt 2>/dev/null || echo MISSING)"
say "recall evals -> cuda:1 (logs/dc_pkf_evals.log)"
nohup scripts/dc_pkf_evals.sh cuda:1 > logs/dc_pkf_evals.log 2>&1 &
say "P_SMT stage 1 sg04s_smt_s0 -> cuda:0 (logs/sg04s_smt_s0.log)"
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --run-name sg04s_smt_s0 \
  --monitor-episodes 6700:7200 --device cuda:0 --vram-limit-gb 10 > logs/sg04s_smt_s0.log 2>&1
say "P_SMT stage 1 exit $?"
