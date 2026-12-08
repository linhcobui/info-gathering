#!/usr/bin/env bash
# P_txt overnight chain (user go, 2026-11-12): after the two 500-episode students are trained,
#   1. (re)train the students at 10k and 100k steps, pick the one that agrees best with Qwen on the 48 Qwen-labelled
#      episodes outside 0-499 (no truth, no test episodes),
#   2. label all 5,000 v3red episodes with it (events_all.npz; 0-499 use the student too, user decision),
#   3. GPU smoke test of the P_txt trainer (falls back to --no-compile if compile fails),
#   4. train P_txt: SD3-FM 8+16 window, RoPE, bidirectional event-log encoder -> AdaLN, from scratch, 200k x 128,
#      held-out 4500-4999, 4090 with an 8 GB cap (ABLATIONS.md §4 compute cap).
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=logs/ptxt_overnight.log
S=/tmp/claude-1012/-home-linhco-info-gathering/61fd9eb1-ac1c-4bcb-9ad6-a5a4b07f4d37/scratchpad
say() { echo "[$(date '+%F %T')] $*"; }
scripts/event_memory_student_500b.sh > logs/event_memory_student_500b_chain.log 2>&1 || { say "students failed"; exit 1; }
TAG=$(pixi run python scripts/event_memory_student.py select cos_500 box_500 cos_500_100k box_500_100k 2>>$LOG | tee -a $LOG | tail -1)
[ -n "$TAG" ] || { say "select failed"; exit 1; }
say "best student: $TAG"
pixi run python scripts/event_memory_student.py label --tag $TAG --device cuda:0 > logs/ptxt_label_$TAG.log 2>&1 || { say "label failed"; exit 1; }
EV=outputs/event_memory/g1_v3red/student/$TAG/events_all.npz
say "labelled: $(tail -1 logs/ptxt_label_$TAG.log | cut -c1-300)"
COMMON="--cache data/cache/drawercube_v3red_train_sd3_64px.zarr --holdout-last 500 --events $EV --batch-size 128 --steps 200000 --validate-every 4000 --device cuda:0 --vram-limit-gb 8"
COMPILE=--compile
pixi run python scripts/train_sd3fm.py $COMMON --run-name smoke_ptxt_gpu --logdir $S/logdir --max-steps 60 --video-every 0 --no-wandb --rollout-windows 8 --val-windows 128 --validate-every 50 > logs/ptxt_smoke.log 2>&1 \
  || { say "smoke with compile failed, retrying without"; COMPILE=--no-compile;
       pixi run python scripts/train_sd3fm.py $COMMON --run-name smoke_ptxt_gpu2 --logdir $S/logdir --max-steps 60 --video-every 0 --no-wandb --rollout-windows 8 --val-windows 128 --validate-every 50 --no-compile > logs/ptxt_smoke2.log 2>&1 || { say "smoke failed"; exit 1; }; }
say "smoke ok ($COMPILE); launching dcv3red_sd3fm_ptxt_s0"
pixi run python scripts/train_sd3fm.py $COMMON $COMPILE --run-name dcv3red_sd3fm_ptxt_s0 > logs/dcv3red_sd3fm_ptxt_s0.log 2>&1
say "training exited with $?"
