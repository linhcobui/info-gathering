#!/usr/bin/env bash
# 2026-11-17: first-probe (inference) and training-episode (generalisation) evals of the CoM-bar P_key-frames+ft and
# P_key-frames (250k) runs, for the experiment-writeup figures.
cd "$(dirname "$0")/.."
for r in ogv4_sd3fm_pkeyframes_fu_frame_ft50k_s0 ogv4_sd3fm_pkeyframes_cont50k_s0; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device cuda:0 --probes first > logs/axes_og_${r}_first.log 2>&1; echo "$r first $?"
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device cuda:0 --first 0 --last 249 --out figures/ogbar_recall/seen > logs/axes_og_${r}_seen.log 2>&1; echo "$r seen $?"
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device cuda:0 --first 250 --last 499 --out figures/ogbar_recall/seen_b > logs/axes_og_${r}_seen_b.log 2>&1; echo "$r seen_b $?"
done
