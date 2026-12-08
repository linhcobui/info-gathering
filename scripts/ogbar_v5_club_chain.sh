#!/usr/bin/env bash
# OGBar v5: bottleneck that penalises I(b_t; x_t) (CLUB) instead of I(h; b) (user 2026-12-03: "maybe the mutual
# information we should really penalise is b_t to x_t" ... "just try it"). Decoder gets u(b) + g(x_t pool4), no min I(Z;H)
# ramp (--no-ramp), fixed CLUB weight: lam 1 (cuda:0) and 10 (cuda:1). Each: bottleneck -> DMT 30k -> carried-b cache.
set -uo pipefail
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
SMT=ogv5k5_smt_reward_unif0_fpd128l2k8_s0
say() { echo "[$(date '+%F %T')] $*"; }
lane() {
  local L=$1 DEV=$2 BN=og5_b8_xtpool4_club$1 UPD=ogpost5_xtpool4_club$1_b8_s0
  say "club$L: bottleneck $BN"
  pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --penalty mix --train-episodes 0:4500 \
    --monitor-episodes 0:4500 --xt-cond pool4 --club-lam $L --no-ramp --device $DEV > logs/com_bottleneck_$BN.log 2>&1 \
    || { say "club$L: bottleneck failed"; return 1; }
  say "club$L: $(grep -E '"stage": "final"' logs/com_bottleneck_$BN.log | head -c 300)"
  pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
    --train-episodes 0:4500 --steps 30000 --device $DEV > logs/$UPD.log 2>&1 || { say "club$L: DMT failed"; return 1; }
  say "club$L: DMT $(grep '"step": 30000' logs/$UPD.log)"
  pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
    --train-episodes 0:4500 --device $DEV > logs/cache_$UPD.log 2>&1 || { say "club$L: b cache failed"; return 1; }
  say "club$L: done"
}
lane 1 cuda:0 &
sleep 120; lane 10 cuda:1 &     # stagger: both write smt_z/<upd> into the same cache zarr at the end
wait; say "all done"
