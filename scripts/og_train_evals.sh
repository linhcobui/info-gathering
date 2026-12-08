#!/usr/bin/env bash
# Fit before generalisation (user 2026-11-23): tilt recall eval (later probes) on TRAINING episodes 0-499 for the OGBar
# memory WMs, plus the CoM probe of the fine-tuned memory on those episodes. 3060 Ti. Out: figures/ogbar_recall_train/.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
DEV=cuda:1; OUT=figures/ogbar_recall_train
ev() { pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$1 --device $DEV --batch 8 --first 0 --last 499 \
         --out $OUT > logs/axes_og_train_$1.log 2>&1; say "$1: $(grep 'probes, running' logs/axes_og_train_$1.log | tail -1)"; }
pixi run python scripts/export_smtft_og.py logdir/sd3fm/ogv4_sd3fm_preward_ft_posterior_s0 --episodes 0:500 --device $DEV \
  > logs/export_ft_train.log 2>&1; say "FT exported for episodes 0-499 (exit $?)"
pixi run python scripts/probe_raw_memory_og.py smt_z/ogv4_sd3fm_preward_ft_posterior_s0 --episodes 0:500 \
  > logs/probe_raw_ft_train.log 2>&1; say "FT memory probe on train"; cat logs/probe_raw_ft_train.log
for R in ogv4_sd3fm_h8f16_cont50k_s0 ogv4_sd3fm_preward_ft_posterior_s0_frozen ogv4_sd3fm_oracle_cview_ft50k_s0 \
         ogv4_sd3fm_oracle_cview_lift_s0; do ev $R; done
say "all done"
