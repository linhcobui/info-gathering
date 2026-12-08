#!/usr/bin/env bash
# Probe each kept checkpoint of the OGBar sufficiency run as it lands (user 2026-11-28; scripts/probe_suff_og.py).
# Threads capped at 8: sklearn on all 32 cores halved the training run's speed (156 -> 78 anchors/s).
# probe_steps_og.py = the same ridge probe the baseline (a4full) got at 10k/20k/30k/40k, for matched-step comparison.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
R=logdir/smt_sd3/ogv4k5_smt_reward_unif0_fpd128l2k8_nce16_s0
for S in 10000 15000 20000 25000 30000 35000 40000; do
  until [ -f $R/step_$S.pt ]; do
    pgrep -f "run-name ogv4k5_smt_reward_unif0_fpd128l2k8_nce16_s0" > /dev/null || { [ -f $R/step_$S.pt ] || { echo "training gone before step $S"; exit 1; }; }
    sleep 60
  done
  sleep 30
  pixi run python scripts/probe_suff_og.py $R/step_$S.pt --device cuda:1 --tag nce > logs/probe_suff_nce_$S.log 2>&1; P=$?
  CUDA_VISIBLE_DEVICES=1 pixi run python scripts/probe_steps_og.py $R/step_$S.pt --steps 0 100 > logs/probe_steps_nce_$S.log 2>&1
  echo "[$(date '+%F %T')] probed $S: exit $P / $?"
done
