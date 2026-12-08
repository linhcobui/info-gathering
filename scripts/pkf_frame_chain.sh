#!/usr/bin/env bash
# 2026-11-16 (user: "use the P_txt+ft recipe for P_key-frames for the CoM bar"): P_key-frames+ft, per-frame clock, on
# OGBar v4. Same recipe as scripts/ptxt_frame_chain.sh ogv4, with the P_key-frames run ogv4_sd3fm_pkeyframes_s0 as the
# teacher and the start point:
#   1) stage 1, per event: distil the P_key-frames encoder (event tokens + FrameEnc of the latent at each write frame)
#      into f_u (10k steps), f_u initialised from the OGBar event student f_v
#   2) stage 1, per frame: write gate + segment loss (10k steps)
#   3) stage 2: WM + per-frame f_u from P_key-frames latest.pt, 50k x 128 windows (8 episodes x 16 windows), full BPTT
#   4) control: P_key-frames continued 50k steps unchanged (equal optimiser steps)
#   5) OGBar tilt recall eval of both (+ positive control)
#     bash scripts/pkf_frame_chain.sh DEVICE [SMOKE=1]
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEV=$1; SMOKE=${2:-0}
P=ogv4_sd3fm_pkeyframes_s0; FV=outputs/event_memory/g1_ogv4/student/box_500_100k/model.pt
CACHE=data/cache/ogbar_v4_train_sd3_64px.zarr; HOLD=500; NTRAIN=4500; SEG=128; FT=50000
S1=10000
if [ "$SMOKE" = 1 ]; then S1=200; FT=60; fi
TAG=$([ "$SMOKE" = 1 ] && echo _smoke || echo "")
SE=logdir/recurrent_student/ogv4_kf_fu_distill_s0$TAG
SF=logdir/recurrent_student/ogv4_kf_fu_frame_distill_s0$TAG
RUN=ogv4_sd3fm_pkeyframes_fu_frame_ft50k_s0$TAG
CT=ogv4_sd3fm_pkeyframes_cont50k_s0$TAG
say() { echo "[$(date '+%F %T')] $*"; }
EVN=$(pixi run python -c "import json;print(json.load(open('logdir/sd3fm/$P/config.json'))['arguments']['events'])" 2>/dev/null | tail -1)

say "stage 1 per event -> $SE"
pixi run python scripts/train_recurrent_student.py --teacher-run logdir/sd3fm/$P --student $FV --out $SE \
  --n-train $NTRAIN --steps $S1 --eval-every $((S1 / 5)) --device $DEV > logs/$(basename $SE).log 2>&1 || { say "failed"; exit 1; }
say "stage 1 per frame -> $SF"
pixi run python scripts/train_recurrent_student_frame.py --teacher-run logdir/sd3fm/$P --init $SE/model.pt --out $SF \
  --n-train $NTRAIN --steps $S1 --eval-every $((S1 / 5)) --seg-len $SEG --device $DEV > logs/$(basename $SF).log 2>&1 \
  || { say "failed"; exit 1; }

COMMON="--cache $CACHE --holdout-last $HOLD --events $EVN --batch-size 128 --steps $FT --validate-every 4000
  --device $DEV --vram-limit-gb 8 --compile --init-from logdir/sd3fm/$P/latest.pt"
[ "$SMOKE" = 1 ] && COMMON="$COMMON --validate-every 50 --no-wandb"
say "stage 2 fine-tune $RUN"
pixi run python scripts/train_sd3fm.py $COMMON --frame-student $SF --episodes-per-step 8 --run-name $RUN \
  > logs/$RUN.log 2>&1; say "exit $?"
say "control $CT"
pixi run python scripts/train_sd3fm.py $COMMON --key-frames --run-name $CT > logs/$CT.log 2>&1; say "exit $?"

for r in $RUN $CT; do
  X=""; [ "$SMOKE" = 1 ] && X="--first 4500 --last 4507 --out figures/ogbar_recall/smoke"
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device $DEV $X > logs/ogbar_recall_$r.log 2>&1
  say "$r eval exit $?"
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device $DEV --control $X \
    > logs/ogbar_recall_${r}_control.log 2>&1; say "$r control exit $?"
done
say done
