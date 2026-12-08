#!/usr/bin/env bash
# 2026-11-12 (user go): P_txt rerun with the raised-cosine student (500 eps, 100k steps) and the write rule
# min-run 2 + gap 40 frames + UniMem (held-out contents 0.78, val F1 vs Qwen 0.52; the box raw-log run was stopped).
set -uo pipefail
cd "$(dirname "$0")/.."
EV=outputs/event_memory/g1_v3red/student/cos_500_100k/events_all_k2_G40.npz
echo "[$(date '+%F %T')] launching dcv3red_sd3fm_ptxt_s0 with $EV"
pixi run python scripts/train_sd3fm.py --cache data/cache/drawercube_v3red_train_sd3_64px.zarr --holdout-last 500 \
  --events $EV --batch-size 128 --steps 200000 --validate-every 4000 --device cuda:0 --vram-limit-gb 8 --compile \
  --run-name dcv3red_sd3fm_ptxt_s0 > logs/dcv3red_sd3fm_ptxt_s0.log 2>&1
echo "[$(date '+%F %T')] training exited with $?"
