#!/usr/bin/env bash
# 2026-11-13: recurrent student stage 1 (10k-step distillation), then recall eval of the frozen P_txt WM with f_u's
# memory, on the 3060 Ti (docs/ABLATIONS.md §10).
cd "$(dirname "$0")/.."
S=logdir/recurrent_student/dcv3red_fu_distill_s0
# pixi run python scripts/train_recurrent_student.py --steps 10000 --eval-every 1000 --out $S --device cuda:1 \
#    > logs/dcv3red_fu_distill_s0.log 2>&1 || exit 1  (stage 1 already done)
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/dcv3red_sd3fm_ptxt_s0 --student $S \
    --device cuda:1 > logs/fu_recall.log 2>&1 || exit 1
pixi run python scripts/drawercube_recall_summary.py figures/drawercube_recall/recall_v3red_dcv3red_sd3fm_ptxt_s0.csv \
    figures/drawercube_recall/recall_v3red_dcv3red_sd3fm_ptxt_s0_dcv3red_fu_distill_s0.csv >> logs/fu_recall.log 2>&1
