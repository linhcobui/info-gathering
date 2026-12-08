#!/usr/bin/env bash
# SEEN twin of wait4u_chain.sh (user 2026-11-30): the 24 seen 4-swap (ball, order) pairs x 2 start lifts x 8
# copies = 384 episodes (48 distinct, each copy its own wait), with still waits spread evenly over
# xi_min bins 5-14 / 15-24 / 25-34 / 35-44 (scripts/generate_shellgame_eval_wait.py --seen4 --copies 8). Then the 64 px + SD3
# caches, the memory caches of the latent-memory models, and K=16 evals of the talk set `latent` (exp_models.py).
#   bash scripts/wait4s_chain.sh   (GPU = the 4090: CUDA_DEVICE_ORDER=PCI_BUS_ID, index 0)
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl
DEV=cuda:0
say() { echo "[$(date +%H:%M:%S)] $*"; }
STORE=data/shellgame_eval_wait4s.zarr
CACHE=data/cache/shellgame_eval_wait4s_sd3_64px.zarr

[ -f $STORE/.zattrs ] && grep -q '"complete": true' $STORE/.zattrs || {
  say "generate"; pixi run python scripts/generate_shellgame_eval_wait.py --seen4 --copies 8 --out $STORE || exit 1; }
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
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck --store wait4s --max-swaps 4 \
    --device $DEV > logs/wait4s_$r.log 2>&1
  say "eval $r exit $? $(tail -1 logs/wait4s_$r.log | grep -o '"exact_find": [0-9.]*')"
done
say done
