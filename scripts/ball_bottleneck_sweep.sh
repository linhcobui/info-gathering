#!/usr/bin/env bash
# Step 1 sweep (user go 2026-11-20): bottleneck b = h(frozen z) for beta in 0.01 0.03 0.1 0.3, 20k steps, all at once on
# DEVICE; then the t-SNE figure. docs/TRIPLETLOSS_TESTS.md section 11.
cd "$(dirname "$0")/.."
DEV=${1:-cuda:1}
for b in 0.01 0.03 0.1 0.3; do
  pixi run python scripts/ball_bottleneck_sg.py --beta $b --steps 20000 --device $DEV > logs/ball_bottleneck_beta$b.log 2>&1 &
done
wait
pixi run python scripts/ball_bottleneck_sg.py --plot > logs/ball_bottleneck_plot.log 2>&1
echo "SWEEP DONE"
