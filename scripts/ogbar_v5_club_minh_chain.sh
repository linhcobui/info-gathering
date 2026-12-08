#!/usr/bin/env bash
# OGBar v5 (user 2026-12-03: "you still need min on history too" ... "try that on 3060"): CLUB I(b; x_t) at fixed lam 1
# PLUS the min I(h; b) ramp (mix estimate) on history, the ramp stopping when b's VALUE drops (--stop-on value: decoder
# loss with a shuffled b minus with its own b, on latents and reward). KL beta 1e-5 so the ramp, not the fixed KL, sets
# I(b; H). Decoder gets u(b) + g(x_t pool4). Then DMT 30k -> carried-b cache. 3060 Ti.
set -uo pipefail
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
SMT=ogv5k5_smt_reward_unif0_fpd128l2k8_s0; BN=og5_b8_xtpool4_club1_minh; UPD=ogpost5_xtpool4_club1_minh_b8_s0; DEV=cuda:1
say() { echo "[$(date '+%F %T')] $*"; }
say "bottleneck $BN"
pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --penalty mix --train-episodes 0:4500 \
  --monitor-episodes 0:4500 --xt-cond pool4 --club-lam 1 --stop-on value --beta 1e-5 --device $DEV \
  > logs/com_bottleneck_$BN.log 2>&1 || { say "bottleneck failed"; exit 1; }
say "$(grep -E '"stage": ("floor"|"stop"|"final")' logs/com_bottleneck_$BN.log | tr '\n' ' ' | head -c 900)"
pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:4500 --steps 30000 --device $DEV > logs/$UPD.log 2>&1 || { say "DMT failed"; exit 1; }
say "DMT $(grep '"step": 30000' logs/$UPD.log)"
pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:4500 --device $DEV > logs/cache_$UPD.log 2>&1 || { say "b cache failed"; exit 1; }
say "done"
