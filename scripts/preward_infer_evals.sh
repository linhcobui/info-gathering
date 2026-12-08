#!/usr/bin/env bash
# Inference-axis evals (infer_a / infer_b, docs/SHELLGAME_DATA.md 7) for P_z->future+reward (frozen z) and its
# fine-tuned version (2026-11-24): cache the frozen SMT z into the shellgame_infer latent cache (under the shared cache
# lock), then eval both stores as scripts/binfo_infer_evals.sh does.
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
( flock 9; pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0 \
    --cache data/cache/shellgame_infer_sd3_64px.zarr --device $DEV > logs/cache_infer_sg04s_smt_reward.log 2>&1 ) 9> logs/.smt_cache.lock
say "cache exit $?"
for WM in sg04s_sd3fm_preward_s0 sg04s_sd3fm_preward_ft_posterior_s0; do
  for st in infer_a infer_b; do
    pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st \
      --max-swaps 3 --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "$WM $st exit $?"
  done
done
say done
