#!/usr/bin/env bash
# Imagined-rollout frames for the recall-eval models on 8 held-out v3red episodes (the first 8 of 4500.. holding 1-3 cubes,
# chosen by true contents only), then the side-by-side videos (scripts/drawercube_recall_videos.py).
set -uo pipefail
cd "$(dirname "$0")/.."
EPS="4501 4502 4504 4507 4508 4512 4514 4515"
D=${DEVICE:-cuda:1}
for RUN in dcv3red_sd3fm_ptxt_s0 dcv3red_sd3fm_ptxt_cont50k_s0 dcv3red_sd3fm_ptxt_fu_ft50k_s0 dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0; do
  echo "[$(date '+%F %T')] $RUN"
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$RUN --device $D --episodes $EPS \
    --save-video --batch-eps 8 2>&1 | grep -vE "Warning|warn|GLFW|accelerate|pip install|^\`\`\`|^\.$" | tail -3
done
