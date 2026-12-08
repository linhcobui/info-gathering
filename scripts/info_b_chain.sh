#!/usr/bin/env bash
# min I(history; b) on the 8-d bottleneck (docs/UPDATE_PENALTY.md 7; user 2026-11-21): ramp lambda on an estimate of
# I(history; b) (CLUB or learned-marginal rate) on top of future prediction (reward x10) + KL 0.001, stop on reward;
# then the DMT updater on the result. Usage: scripts/info_b_chain.sh PENALTY DEVICE
cd "$(dirname "$0")/.."
P=$1; DEV=$2; NAME=smtdec_b8_info$P
pixi run python scripts/ball_bottleneck_upd_sg.py --device $DEV --coef-reward 10 --watch bce,reveal_bce \
  --penalty $P --name $NAME > logs/ball_bottleneck_$NAME.log 2>&1 || exit 1
pixi run python scripts/ball_post_updater_sg.py train --name bpost_info${P}_b8_s0 --bottleneck outputs/ball_bottleneck/$NAME \
  --device $DEV > logs/bpost_info${P}_b8_s0.log 2>&1
echo "chain $P done"
