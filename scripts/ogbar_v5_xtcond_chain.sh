#!/usr/bin/env bash
# OGBar v5: bottleneck with the current frame x_t fed to the frozen decoder next to b (user 2026-12-03: "put in the full
# latent and coarse to try ... just for x_t"), so min I can drop the pose b carried. Two lanes: full (cuda:0), pool4
# (cuda:1). Each: bottleneck (a4rr recipe + --xt-cond) -> DMT 30k -> carried-b cache. The WM retrain waits for a go.
set -uo pipefail
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
SMT=ogv5k5_smt_reward_unif0_fpd128l2k8_s0
say() { echo "[$(date '+%F %T')] $*"; }
lane() {
  local X=$1 DEV=$2 BN=og5_a4rr_b8_infomix_xt$1 UPD=ogpost5_a4rr_infomix_xt$1_b8_s0
  say "$X: bottleneck $BN"
  pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --penalty mix --train-episodes 0:4500 \
    --monitor-episodes 0:4500 --abs-floor bce=1e-3 --xt-cond $X --device $DEV > logs/com_bottleneck_$BN.log 2>&1 \
    || { say "$X: bottleneck failed"; return 1; }
  say "$X: $(grep -E '"stage": ("stop"|"final")' logs/com_bottleneck_$BN.log | tr '\n' ' ' | head -c 400)"
  pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
    --train-episodes 0:4500 --steps 30000 --device $DEV > logs/$UPD.log 2>&1 || { say "$X: DMT failed"; return 1; }
  say "$X: DMT $(grep '"step": 30000' logs/$UPD.log)"
  pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
    --train-episodes 0:4500 --device $DEV > logs/cache_$UPD.log 2>&1 || { say "$X: b cache failed"; return 1; }
  say "$X: done"
}
lane full cuda:0 &
sleep 120; lane pool4 cuda:1 &     # stagger: both write smt_z/<upd> into the same cache zarr at the end
wait; say "all done"
