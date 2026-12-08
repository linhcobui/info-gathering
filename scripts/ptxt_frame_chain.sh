#!/usr/bin/env bash
# 2026-11-15 (user go): P_txt+ft, per-frame clock ("BPTT through all time", docs/ABLATIONS.md §10) on the 3-cup shell
# game 0-4 (sg04s) and the CoM bar (ogv4), the same recipe as dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0:
#   1) stage 1, per event: distil the P_txt encoder f_z into f_u (10k steps)
#   2) stage 1, per frame: write gate + segment loss (10k steps)
#   3) stage 2: WM + per-frame f_u from P_txt latest.pt, 50k x 128 windows (8 episodes x 16 windows per step), full BPTT
#   4) control: P_txt continued 50k steps, same recipe minus f_u (equal optimiser steps)
#   5) recall eval of both (OGBar: tilt recall + control; shell game: eval v2 0-4 swaps, K 16)
#     bash scripts/ptxt_frame_chain.sh ogv4|sg04s DEVICE [SMOKE=1]
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV=$1; DEV=$2; SMOKE=${3:-0}
case $ENV in
  ogv4)  P=ogv4_sd3fm_ptxt_s0; FV=outputs/event_memory/g1_ogv4/student/box_500_100k/model.pt
         CACHE=data/cache/ogbar_v4_train_sd3_64px.zarr; HOLD=500; NTRAIN=4500; SEG=128; FT=50000 ;;
  sg04s) P=sg04s_sd3fm_ptxt_s0; FV=outputs/event_memory/g1_sg04s_20fps/student/cos_500_100k/model.pt
         CACHE=data/cache/shellgame_train04s_sd3_64px.zarr; HOLD=0; NTRAIN=6700; SEG=48; FT=50000 ;;
  *) echo "env: ogv4 | sg04s"; exit 1 ;;
esac
S1=10000; EVAL=""
if [ "$SMOKE" = 1 ]; then S1=200; FT=60; EVAL=smoke; fi
TAG=$([ "$SMOKE" = 1 ] && echo _smoke || echo "")
SE=logdir/recurrent_student/${ENV}_fu_distill_s0$TAG
SF=logdir/recurrent_student/${ENV}_fu_frame_distill_s0$TAG
RUN=${ENV}_sd3fm_ptxt_fu_frame_ft50k_s0$TAG
CT=${ENV}_sd3fm_ptxt_cont50k_s0$TAG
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
pixi run python scripts/train_sd3fm.py $COMMON --run-name $CT > logs/$CT.log 2>&1; say "exit $?"

for r in $RUN $CT; do
  if [ $ENV = ogv4 ]; then
    X=""; [ "$SMOKE" = 1 ] && X="--first 4500 --last 4507 --out figures/ogbar_recall/smoke"
    pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device $DEV $X > logs/ogbar_recall_$r.log 2>&1
    say "$r eval exit $?"
    pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device $DEV --control $X \
      > logs/ogbar_recall_${r}_control.log 2>&1; say "$r control exit $?"
  else
    X=""; [ "$SMOKE" = 1 ] && X="--episodes 0,5,40,160"
    pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --max-swaps 4 --device $DEV \
      --events outputs/event_memory/g1_sg04s_20fps/student/cos_500_100k/events_shellgame_eval_v2_k2_G0_rep.npz $X \
      > logs/eval_shellgame_$r.log 2>&1; say "$r eval exit $?"
  fi
done
say done
