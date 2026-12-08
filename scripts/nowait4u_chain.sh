#!/usr/bin/env bash
# Unseen store in the trained range (user 2026-11-30): every unseen (ball, 4-swap order) pair x 2 start lifts = 438
# episodes with NO added wait, so xi_min only takes the training values (5 / 11 / 17 / 23). Caches + K=16 evals of
# the talk set `latent`.  bash scripts/nowait4u_chain.sh
#   bash scripts/nowait4u_chain.sh   (GPU = the 4090: CUDA_DEVICE_ORDER=PCI_BUS_ID, index 0)
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl
DEV=cuda:0
say() { echo "[$(date +%H:%M:%S)] $*"; }
STORE=data/shellgame_eval_nowait4u.zarr
CACHE=data/cache/shellgame_eval_nowait4u_sd3_64px.zarr

[ -f $STORE/.zattrs ] && grep -q '"complete": true' $STORE/.zattrs || {
  say "generate"; pixi run python scripts/generate_shellgame_eval_wait.py --unseen4 --no-wait --out $STORE || exit 1; }
say "SD3 cache"
pixi run python scripts/cache_sd3_latents.py --zarr $STORE --device $DEV --encode-batch 32 || exit 1
(
  flock 9
  for r in sg04s_smt_unif0p1_s0 sg04s_smt_hist_unif0p1_s0 sg04s_smt_reward_unif0p1_s0; do
    say "smt_z $r"
    pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$r --cache $CACHE --device $DEV || exit 1
  done
  say "pstates z"
  pixi run python scripts/pstates_updater_sg.py cache --name pstates_qwen24_s0 --device $DEV --cache $CACHE || exit 1
) 9> logs/.smt_cache.lock || { say "memory caches failed"; exit 1; }
for rc in sg04s_sd3fm_h8f16_s0:ema_060k.pt sg04s_sd3fm_phist_s0:final_ema.pt sg04s_sd3fm_psmt_s0:final_ema.pt \
          sg04s_sd3fm_preward_s0:final_ema.pt sg04s_sd3fm_pstates_s0:final_ema.pt; do
  r=${rc%%:*}; ck=${rc#*:}
  say "eval $r"
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck --store nowait4u --max-swaps 4 \
    --device $DEV > logs/nowait4u_$r.log 2>&1
  say "eval $r exit $? $(tail -1 logs/nowait4u_$r.log | grep -o '"exact_find": [0-9.]*')"
done
say done
