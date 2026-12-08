#!/usr/bin/env bash
# 2026-11-16 (user go): P_key-frames+ft on cube-drawer (drawercube v3red), the P_txt+ft per-frame recipe
# (scripts/pkf_frame_chain.sh for the CoM bar, scripts/fu_frame_chain.sh for P_txt on v3red), P_key-frames
# dcv3red_sd3fm_pkeyframes_s0 as teacher and start point:
#   1) stage 1 per event: distil its encoder (event tokens + latent key frames) into f_u (10k steps)
#   2) stage 1 per frame: write gate + segment loss (10k steps, segments of 128 frames)
#   3) stage 2: WM + per-frame f_u from P_key-frames latest.pt, 50k x 128 windows (8 episodes x 16), full BPTT
#   4) control: P_key-frames continued 50k steps unchanged ("P_key-frames (250k)")
#   5) recall eval on held-out 4500-4999 and on training episodes 0-249 / 250-499 (generalisation) for both
#     bash scripts/dc_pkf_chain.sh DEVICE
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
P=dcv3red_sd3fm_pkeyframes_s0
FV=outputs/event_memory/g1_v3red/student/cos_500_100k/model.pt
EV=outputs/event_memory/g1_v3red/student/cos_500_100k/events_all_k2_G40.npz
CACHE=data/cache/drawercube_v3red_train_sd3_64px.zarr
SE=logdir/recurrent_student/dcv3red_kf_fu_distill_s0
SF=logdir/recurrent_student/dcv3red_kf_fu_frame_distill_s0
RUN=dcv3red_sd3fm_pkeyframes_fu_frame_ft50k_s0
CT=dcv3red_sd3fm_pkeyframes_cont50k_s0

say "stage 1 per event -> $SE"
pixi run python scripts/train_recurrent_student.py --teacher-run logdir/sd3fm/$P --student $FV --out $SE \
  --n-train 4500 --steps 10000 --eval-every 2000 --device $DEV > logs/$(basename $SE).log 2>&1 || { say "failed"; exit 1; }
say "stage 1 per frame -> $SF"
pixi run python scripts/train_recurrent_student_frame.py --teacher-run logdir/sd3fm/$P --init $SE/model.pt --out $SF \
  --n-train 4500 --steps 10000 --eval-every 2000 --seg-len 128 --device $DEV > logs/$(basename $SF).log 2>&1 \
  || { say "failed"; exit 1; }
COMMON="--cache $CACHE --holdout-last 500 --events $EV --batch-size 128 --steps 50000 --validate-every 4000
  --device $DEV --vram-limit-gb 8 --compile --init-from logdir/sd3fm/$P/latest.pt"
say "stage 2 fine-tune $RUN"
pixi run python scripts/train_sd3fm.py $COMMON --frame-student $SF --episodes-per-step 8 --run-name $RUN \
  > logs/$RUN.log 2>&1; say "exit $?"
say "control $CT"
pixi run python scripts/train_sd3fm.py $COMMON --key-frames --run-name $CT > logs/$CT.log 2>&1; say "exit $?"

for r in $RUN $CT; do
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$r --device $DEV \
    > logs/recall_$r.log 2>&1; say "$r held-out eval exit $?"
  for rng in "0 249 seen" "250 499 seen_b"; do
    set -- $rng
    pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$r --device $DEV --first $1 --last $2 \
      --out figures/drawercube_recall/$3 > logs/recall_${r}_$3.log 2>&1; say "$r $3 eval exit $?"
  done
done
say done
