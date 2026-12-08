#!/usr/bin/env bash
# 2026-11-13 overnight (user go): recurrent student stage 2 + equal-steps control, then recall evals, on the 3060 Ti
# (docs/ABLATIONS.md §10). Both start from dcv3red_sd3fm_ptxt_s0/latest.pt (step 200k), fresh optimiser, 50k steps
# x 128 windows, same settings as P_txt. On a failure (e.g. out of memory) a run is retried once with --grad-accum 2.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EV=outputs/event_memory/g1_v3red/student/cos_500_100k/events_all_k2_G40.npz
INIT=logdir/sd3fm/dcv3red_sd3fm_ptxt_s0/latest.pt
COMMON="--cache data/cache/drawercube_v3red_train_sd3_64px.zarr --holdout-last 500 --events $EV --batch-size 128
  --steps 50000 --validate-every 4000 --device cuda:1 --vram-limit-gb 8 --compile --init-from $INIT"
train() {   # name, extra args...
  local name=$1; shift
  echo "[$(date '+%F %T')] $name"
  pixi run python scripts/train_sd3fm.py $COMMON --run-name $name "$@" > logs/$name.log 2>&1 && return 0
  echo "[$(date '+%F %T')] $name failed ($(tail -1 logs/$name.log | cut -c1-200)); retry with --grad-accum 2"
  rm -rf logdir/sd3fm/$name; mv logs/$name.log logs/$name.failed.log
  pixi run python scripts/train_sd3fm.py $COMMON --run-name $name --grad-accum 2 "$@" > logs/$name.log 2>&1
}
recall() {  # run name, extra args...
  local run=$1; shift
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$run --device cuda:1 "$@" \
    > logs/recall_$run.log 2>&1
  echo "[$(date '+%F %T')] recall $run exited $?"
}
FT=dcv3red_sd3fm_ptxt_fu_ft50k_s0
CT=dcv3red_sd3fm_ptxt_cont50k_s0
train $FT --recurrent-student logdir/recurrent_student/dcv3red_fu_distill_s0 && recall $FT
train $CT && recall $CT
R=figures/drawercube_recall
pixi run python scripts/drawercube_recall_summary.py $R/recall_v3red_dcv3red_sd3fm_ptxt_s0.csv \
  $R/recall_v3red_dcv3red_sd3fm_ptxt_s0_dcv3red_fu_distill_s0.csv $R/recall_v3red_$FT.csv $R/recall_v3red_$CT.csv \
  > logs/fu_finetune_summary.log 2>&1
echo "[$(date '+%F %T')] done"
