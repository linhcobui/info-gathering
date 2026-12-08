#!/usr/bin/env bash
# Step 1 v2 sweep: bottleneck through the frozen SMT decoder, beta 0.001 / 0.003 / 0.01 (KL in nats per sample vs
# losses that are means over ~60 future frames), 8k steps x 48, after the v1 sweep frees the GPU; then the figure.
cd "$(dirname "$0")/.."
DEV=${1:-cuda:1}
until grep -q "REST DONE" logs/ball_bottleneck_rest.log 2>/dev/null; do sleep 20; done
for b in 0.001 0.003 0.01; do
  pixi run python scripts/ball_bottleneck_smtdec_sg.py --beta $b --device $DEV > logs/ball_bottleneck_smtdec_beta$b.log 2>&1 &
done
wait
pixi run python scripts/ball_bottleneck_sg.py --plot > logs/ball_bottleneck_plot.log 2>&1
echo "V2 DONE"
