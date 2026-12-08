#!/usr/bin/env bash
# 33% -> 50% inference test on UNSEEN 4-swap orders (user 2026-12-01): generate data/shellgame_infer4u.zarr, its SD3
# cache, every memory the talk's latent models read, then K=16 evals of the 7 WMs on --store infer4u --max-swaps 4,
# split over the 4090 (PCI 0, shared) and the 3060 Ti (PCI 1).
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
STORE=data/shellgame_infer4u.zarr; C=data/cache/shellgame_infer4u_sd3_64px.zarr
say() { echo "[$(date +%H:%M:%S)] $*"; }
[ -e $STORE ] || MUJOCO_GL=egl pixi run python scripts/generate_shellgame_infer4u.py --out $STORE || exit 1; say "store"
export CUDA_VISIBLE_DEVICES=1; DEV=cuda:0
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
ev() {  # gpu, then run:checkpoint ...
  local gpu=$1; shift
  for rc in "$@"; do
    r=${rc%%:*}; ck=${rc#*:}
    CUDA_VISIBLE_DEVICES=$gpu pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck \
      --store infer4u --max-swaps 4 --device cuda:0 > logs/infer4u_$r.log 2>&1; say "eval $r (gpu $gpu) exit $?"
  done
}
ev 0 sg04s_sd3fm_preward_s0:final_ema.pt sg04s_sd3fm_h8f16_s0:ema_060k.pt sg04s_sd3fm_pbinfomix_s0:final_ema.pt \
     sg04s_sd3fm_pstates_s0:final_ema.pt &
ev 1 sg04s_sd3fm_psmt_s0:final_ema.pt sg04s_sd3fm_phist_s0:final_ema.pt sg04s_sd3fm_pbpost_s0:final_ema.pt &
wait
say done
