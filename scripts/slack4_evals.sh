#!/usr/bin/env bash
# Slack eval (user 2026-11-21): caches for data/shellgame_eval_slack4.zarr (64 px rgb, SD3 latents, frozen SMT z,
# carried b of each updater), then eval the world models with --store slack4 (max 4 swaps).
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
S=data/shellgame_eval_slack4.zarr; C=data/cache/shellgame_eval_slack4_sd3_64px.zarr
pixi run python -c "import sys; sys.path.insert(0,'src'); from info_gathering.dataset_shellgame import resolve_store; print(resolve_store('$S', 64))" > logs/slack4_rgb64.log 2>&1; say "rgb64 $?"
pixi run python scripts/cache_sd3_latents.py --zarr $S --device $DEV > logs/slack4_sd3.log 2>&1; say "sd3 $?"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0 --cache $C --device $DEV > logs/slack4_z.log 2>&1; say "z $?"
for U in bpost_b8_s0 bpost_infomog_b8_s0 bpost_infomix_b8_s0; do
  pixi run python scripts/ball_post_updater_sg.py cache --name $U --device $DEV --cache $C > logs/slack4_cache_$U.log 2>&1; say "b $U $?"
done
for rc in sg04s_sd3fm_pbinfomog_s0:final_ema.pt sg04s_sd3fm_pbpost_s0:final_ema.pt sg04s_sd3fm_preward_s0:final_ema.pt \
          sg04s_sd3fm_h8f16_s0:ema_060k.pt sg04s_sd3fm_pbinfomix_s0:final_ema.pt; do
  r=${rc%%:*}; ck=${rc##*:}
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck --store slack4 --max-swaps 4 \
    --device $DEV > logs/h4_${r}_slack4.log 2>&1; say "eval $r $?"
done
say done
