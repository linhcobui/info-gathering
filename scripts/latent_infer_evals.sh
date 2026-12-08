#!/usr/bin/env bash
# Inference axis for the talk's latent memories (user 2026-12-01): cache the missing memories into the shellgame_infer
# latent cache, then eval infer_a / infer_b (K=16, 0-3 swaps). 4090 (PCI index 0, shared).
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
DEV=cuda:0; C=data/cache/shellgame_infer_sd3_64px.zarr
say() { echo "[$(date +%H:%M:%S)] $*"; }
(
  flock 9
  for r in sg04s_smt_unif0p1_s0 sg04s_smt_hist_unif0p1_s0; do
    pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$r --cache $C --device $DEV; say "cache $r exit $?"
  done
  pixi run python scripts/pstates_updater_sg.py cache --name pstates_qwen24_s0 --device $DEV --cache $C; say "cache pstates exit $?"
  pixi run python scripts/ball_post_updater_sg.py cache --name bpost_infomix_b8_s0 --device $DEV --cache $C; say "cache infomix exit $?"
) 9> logs/.smt_cache.lock
for WM in sg04s_sd3fm_psmt_s0 sg04s_sd3fm_phist_s0 sg04s_sd3fm_pstates_s0 sg04s_sd3fm_pbinfomix_s0; do
  for st in infer_a infer_b; do
    pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st \
      --max-swaps 3 --device $DEV > logs/infer_${WM}_$st.log 2>&1; say "$WM $st exit $?"
  done
done
say done
