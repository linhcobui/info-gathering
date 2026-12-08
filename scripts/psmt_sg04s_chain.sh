#!/usr/bin/env bash
# P_SMT stage 2 on the shell game 0-4 (user go 2026-11-17): MemoryAdaLNWM on the frozen SMT teacher z
# (smt_z/sg04s_smt_unif0p1_s0), recipe = sg04s P_txt (60k x 128 windows, RoPE, from scratch), then eval v2 0-4, K 16.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
RUN=sg04s_sd3fm_psmt_s0
KEY=smt_z/sg04s_smt_unif0p1_s0
say "train $RUN on $DEV"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --memory-key $KEY \
  --run-name $RUN --batch-size 128 --steps 60000 --validate-every 4000 --device $DEV --vram-limit-gb 10 \
  > logs/$RUN.log 2>&1 || { say "train failed"; exit 1; }
say "eval v2 0-4"
pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$RUN --checkpoint final_ema.pt --store v2 --max-swaps 4 \
  --device $DEV > logs/axes_sg_${RUN}_v2.log 2>&1; say "eval exit $?"
say done
