#!/usr/bin/env bash
# 2026-11-16 (user go): P_key-frames on the 3-cup shell game 0-4 (sg04s), then P_key-frames+ft and its equal-steps
# control, the same recipes as P_txt there (scripts/sg04s20_student_ptxt.sh, 60k steps) and as the CoM-bar
# P_key-frames+ft (scripts/pkf_frame_chain.sh / scripts/ptxt_frame_chain.sh sg04s):
#   0) P_key-frames sg04s_sd3fm_pkeyframes_s0: P_txt's recipe + --key-frames, 60k x 128 windows
#   1) stage 1 per event: distil its encoder (event tokens + latent key frames) into f_u (10k steps)
#   2) stage 1 per frame: write gate + segment loss (10k steps, segments of 48 frames)
#   3) stage 2: WM + per-frame f_u from P_key-frames latest.pt, 50k x 128 windows (8 episodes x 16), full BPTT
#   4) control: P_key-frames continued 50k steps unchanged
#   5) shell-game evals of all three: eval-wait (recall), eval v2 0-4 (generalisation), infer A / B (inference)
#     bash scripts/sg04s_pkf_chain.sh DEVICE
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
SD=outputs/event_memory/g1_sg04s_20fps/student/cos_500_100k
EV=$SD/events_all_k2_G0_rep.npz; FV=$SD/model.pt
CACHE=data/cache/shellgame_train04s_sd3_64px.zarr
P=sg04s_sd3fm_pkeyframes_s0
SE=logdir/recurrent_student/sg04s_kf_fu_distill_s0
SF=logdir/recurrent_student/sg04s_kf_fu_frame_distill_s0
RUN=sg04s_sd3fm_pkeyframes_fu_frame_ft50k_s0
CT=sg04s_sd3fm_pkeyframes_cont50k_s0

if [ ! -f logdir/sd3fm/$P/final_ema.pt ]; then
  say "train $P"
  pixi run python scripts/train_sd3fm.py --cache $CACHE --holdout-last 0 --events $EV --key-frames --batch-size 128 \
    --steps 60000 --validate-every 4000 --device $DEV --compile --run-name $P > logs/$P.log 2>&1
  say "exit $?"; [ -f logdir/sd3fm/$P/final_ema.pt ] || { say "no $P/final_ema.pt"; exit 1; }
fi
say "stage 1 per event -> $SE"
pixi run python scripts/train_recurrent_student.py --teacher-run logdir/sd3fm/$P --student $FV --out $SE \
  --n-train 6700 --steps 10000 --eval-every 2000 --device $DEV > logs/$(basename $SE).log 2>&1 || { say "failed"; exit 1; }
say "stage 1 per frame -> $SF"
pixi run python scripts/train_recurrent_student_frame.py --teacher-run logdir/sd3fm/$P --init $SE/model.pt --out $SF \
  --n-train 6700 --steps 10000 --eval-every 2000 --seg-len 48 --device $DEV > logs/$(basename $SF).log 2>&1 \
  || { say "failed"; exit 1; }
COMMON="--cache $CACHE --holdout-last 0 --events $EV --batch-size 128 --steps 50000 --validate-every 4000
  --device $DEV --vram-limit-gb 8 --compile --init-from logdir/sd3fm/$P/latest.pt"
say "stage 2 fine-tune $RUN"
pixi run python scripts/train_sd3fm.py $COMMON --frame-student $SF --episodes-per-step 8 --run-name $RUN \
  > logs/$RUN.log 2>&1; say "exit $?"
say "control $CT"
pixi run python scripts/train_sd3fm.py $COMMON --key-frames --run-name $CT > logs/$CT.log 2>&1; say "exit $?"

for r in $P $RUN $CT; do
  for st in wait04 v2 infer_a infer_b; do
    case $st in wait04) E=$SD/events_shellgame_eval_wait04_k2_G0_rep.npz ;; v2) E=$SD/events_shellgame_eval_v2_k2_G0_rep.npz ;;
                infer_*) E=$SD/events_shellgame_infer_k2_G0_rep.npz ;; esac
    pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --store $st --max-swaps 4 --device $DEV \
      --events $E > logs/eval_shellgame_${r}_$st.log 2>&1; say "$r $st eval exit $?"
  done
done
say done
