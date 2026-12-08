#!/usr/bin/env bash
# Control for the OGBar carried b: same bottleneck + reward x10 fine-tune, no I(h; b) term, then DMT read-out only.
cd "$(dirname "$0")/.."
DEV=${1:-cuda:1}
while [ ! -f outputs/com_bottleneck/og_b8_infomog/stage1.pt ]; do sleep 60; done
pixi run python scripts/com_bottleneck_og.py --name og_b8_ctl --no-ramp --device $DEV > logs/com_bottleneck_og_b8_ctl.log 2>&1 || exit 1
pixi run python scripts/com_post_updater_og.py train --name ogpost_ctl_b8_s0 --bottleneck outputs/com_bottleneck/og_b8_ctl \
  --device $DEV > logs/ogpost_ctl_b8_s0.log 2>&1
echo "[$(date '+%F %T')] control done"
