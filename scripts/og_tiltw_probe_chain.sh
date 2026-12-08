#!/usr/bin/env bash
# OGBar SMT stage 1 with privileged tilt-change weights (user 2026-11-22): wait for the run, cache z, probe for CoM.
cd "$(dirname "$0")/.."
R=ogv4k5_smt_reward_tiltw10_s0
while [ ! -f logdir/smt_sd3/$R/final.pt ] || pgrep -f "run-name $R" > /dev/null; do sleep 60; done
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$R --cache data/cache/ogbar_v4_k5_sd3_64px.zarr \
  --device cuda:0 --overwrite > logs/cache_$R.log 2>&1
pixi run python scripts/probe_com_z_og.py smt_z/ogv4k5_smt_reward_unif0p1_s0 smt_z/$R > logs/probe_com_$R.log 2>&1
echo "[$(date '+%F %T')] done"
