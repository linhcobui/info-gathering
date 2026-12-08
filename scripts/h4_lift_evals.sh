#!/usr/bin/env bash
# H4 shell-game temporal recall on real trajectories (user 2026-11-17): P_future, P_ctx, P_ctx=h_t on the real-end-lift
# stores (scripts/build_shellgame_lift_stores.py). Usage: scripts/h4_lift_evals.sh STORE DEVICE
set -uo pipefail
cd "$(dirname "$0")/.."
ST=$1; DEV=${2:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
for rc in sg04s_sd3fm_psmt_s0:final_ema.pt sg04s_sd3fm_h8f16_s0:ema_060k.pt sg3_sd3fm_full_s0:final_ema.pt; do
  r=${rc%%:*}; ck=${rc##*:}
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck --store $ST --max-swaps 4 \
    --device $DEV > logs/h4_${r}_$ST.log 2>&1
  say "$r $ST exit $?"
done
say done
