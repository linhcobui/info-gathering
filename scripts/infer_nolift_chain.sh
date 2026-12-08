#!/usr/bin/env bash
# "Before" half of the 33% -> 50% inference test (user 2026-12-01): SD3 cache of the no-lift store, every memory the
# talk's latent models read, then K=16 evals of the 7 WMs on --store infer_nolift. 4090 (PCI index 0, shared).
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
DEV=cuda:0; STORE=data/shellgame_infer_nolift.zarr; C=data/cache/shellgame_infer_nolift_sd3_64px.zarr
say() { echo "[$(date +%H:%M:%S)] $*"; }
pixi run python scripts/cache_sd3_latents.py --zarr $STORE --device $DEV --encode-batch 32 || exit 1; say "SD3 cache"
(
  flock 9
  for r in sg04s_smt_unif0p1_s0 sg04s_smt_hist_unif0p1_s0 sg04s_smt_reward_unif0p1_s0; do
    pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$r --cache $C --device $DEV; say "cache $r exit $?"
  done
  pixi run python scripts/pstates_updater_sg.py cache --name pstates_qwen24_s0 --device $DEV --cache $C; say "cache pstates exit $?"
  for u in bpost_b8_s0 bpost_infomix_b8_s0; do
    pixi run python scripts/ball_post_updater_sg.py cache --name $u --device $DEV --cache $C; say "cache $u exit $?"
  done
) 9> logs/.smt_cache.lock
for rc in sg04s_sd3fm_h8f16_s0:ema_060k.pt sg04s_sd3fm_phist_s0:final_ema.pt sg04s_sd3fm_psmt_s0:final_ema.pt \
          sg04s_sd3fm_preward_s0:final_ema.pt sg04s_sd3fm_pstates_s0:final_ema.pt sg04s_sd3fm_pbpost_s0:final_ema.pt \
          sg04s_sd3fm_pbinfomix_s0:final_ema.pt; do
  r=${rc%%:*}; ck=${rc#*:}
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck --store infer_nolift --max-swaps 3 \
    --device $DEV > logs/infer_nolift_$r.log 2>&1; say "eval $r exit $?"
done
say done
