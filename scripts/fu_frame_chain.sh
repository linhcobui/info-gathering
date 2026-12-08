#!/usr/bin/env bash
# 2026-11-14 (user go): per-frame recurrent student, "BPTT through all time" (docs/ABLATIONS.md §10), 3060 Ti.
# 1) wait for the per-frame distillation; 2) recall of the frozen P_txt WM with its memory (start point check);
# 3) fine-tune WM + per-frame f_u from P_txt latest.pt, 50k x 128 windows (8 episodes x 16 windows per step), full
#    BPTT from frame 0; 4) recall eval; 5) summary next to P_txt, P_txt+ft and the control.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=logdir/recurrent_student/dcv3red_fu_frame_distill_s0
P=logdir/sd3fm/dcv3red_sd3fm_ptxt_s0
RUN=dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0
R=figures/drawercube_recall
while pgrep -f "scripts/train_recurrent_student_frame.py" >/dev/null; do sleep 30; done
[ -f $S/model.pt ] || { echo "no $S/model.pt"; exit 1; }
echo "[$(date '+%F %T')] recall: frozen P_txt WM + per-frame student"
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run $P --student $S --device cuda:1 \
  > logs/recall_frame_distill.log 2>&1
echo "[$(date '+%F %T')] fine-tune $RUN"
pixi run python scripts/train_sd3fm.py --cache data/cache/drawercube_v3red_train_sd3_64px.zarr --holdout-last 500 \
  --events outputs/event_memory/g1_v3red/student/cos_500_100k/events_all_k2_G40.npz --frame-student $S \
  --episodes-per-step 8 --batch-size 128 --steps 50000 --validate-every 4000 --device cuda:1 --vram-limit-gb 8 \
  --compile --init-from $P/latest.pt --run-name $RUN > logs/$RUN.log 2>&1
echo "[$(date '+%F %T')] training exited $?"
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$RUN --device cuda:1 \
  > logs/recall_$RUN.log 2>&1
echo "[$(date '+%F %T')] recall exited $?"
pixi run python scripts/drawercube_recall_summary.py $R/recall_v3red_dcv3red_sd3fm_ptxt_s0.csv \
  $R/recall_v3red_dcv3red_sd3fm_ptxt_s0_dcv3red_fu_frame_distill_s0.csv $R/recall_v3red_dcv3red_sd3fm_ptxt_fu_ft50k_s0.csv \
  $R/recall_v3red_dcv3red_sd3fm_ptxt_cont50k_s0.csv $R/recall_v3red_$RUN.csv > logs/fu_frame_summary.log 2>&1
echo "[$(date '+%F %T')] done"
