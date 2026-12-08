#!/usr/bin/env bash
# OGBar v4 ablations overnight (docs/ABLATIONS.md §9; user go 2026-11-13 "k=1, probe tilt, RoPE, on the 4090", then
# "auto mode"). Everything on the 4090, in this order (vLLM needs the whole GPU, so Qwen runs alone):
#   1. wait for Qwen discovery + consolidation (scripts/ogv4_qwen_discover.sh)
#   2. Qwen causal annotation of training episodes 0-499 (student training set) and of the 50 G1 'annotate' episodes
#      (those outside 0-499 are the student's selection set), same settings as v3red
#   3. at once: P_ctx (ogv4_sd3fm_h8f16_s0), P_inf (ogv4_sd3fm_full_c32_s0) and the students (cos, box; 100k steps)
#   4. pick the student by F1 vs Qwen on the selection episodes; label all 5,000 episodes, min run 2 + gap 40 (v3red)
#   5. when P_ctx is done: P_txt (ogv4_sd3fm_ptxt_s0) and P_key-frames (ogv4_sd3fm_pkeyframes_s0)
#   6. after every run: tilt-recall eval + positive control (scripts/ogbar_recall_eval.py)
# All runs: 200k steps, RoPE, k = 1, held-out 4500-4999, 8 GB cap each.
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CACHE=data/cache/ogbar_v4_train_sd3_64px.zarr
G="pixi run -e vllm python scripts/event_memory_g1.py --dataset ogv4"
S="pixi run python scripts/event_memory_student.py --dataset ogv4"
COMMON="--cache $CACHE --holdout-last 500 --device cuda:0 --vram-limit-gb 8"

evals() {   # run name
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$1 > logs/ogbar_recall_$1.log 2>&1; say "$1 eval exit $?"
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$1 --control > logs/ogbar_recall_$1_control.log 2>&1
  say "$1 control exit $?"
}
train8() {  # run name, extra args
  local RUN=$1; shift; mkdir -p logdir/sd3fm/$RUN
  pixi run python scripts/train_sd3fm.py $COMMON --batch-size 128 --steps 200000 --validate-every 4000 --compile \
    --run-name $RUN "$@" >> logdir/sd3fm/$RUN/train.log 2>&1
  say "$RUN exit $?"; evals $RUN
}
full() {
  local RUN=ogv4_sd3fm_full_c32_s0; mkdir -p logdir/sd3fm/$RUN
  pixi run python scripts/train_sd3fm_full.py $COMMON --episodes-per-step 1 --chunks-per-step 32 --steps 200000 \
    --run-name $RUN >> logdir/sd3fm/$RUN/train.log 2>&1
  say "$RUN exit $?"; evals $RUN
}

until grep -q "\] done" logs/ogv4_qwen_discover.log 2>/dev/null; do sleep 60; done
[ -f outputs/event_memory/g1_ogv4/schema.json ] || { say "no schema.json: stop"; exit 1; }
say "2. annotate 0-499"
CUDA_VISIBLE_DEVICES=0 $G annotate --range 0-499 --chunk 100 --gpu-mem 0.85 --max-num-seqs 25 \
  > logs/event_memory_ogv4_annotate_0_499.log 2>&1 || say "annotate 0-499 exit $?"
say "2b. annotate the 50 G1 episodes"
CUDA_VISIBLE_DEVICES=0 $G annotate --gpu-mem 0.85 --max-num-seqs 25 > logs/event_memory_ogv4_annotate_50.log 2>&1 \
  || say "annotate 50 exit $?"
say "annotated: $(ls outputs/event_memory/g1_ogv4/annotate | wc -l) episodes"

say "3. P_ctx, P_inf and the students"
train8 ogv4_sd3fm_h8f16_s0 > logs/ogv4_ctx_chain.log 2>&1 &
CTX=$!
full > logs/ogv4_inf_chain.log 2>&1 &
INF=$!
$S train --target cos --tag cos_500_100k --steps 100000 --device cuda:0 > logs/ogv4_student_cos.log 2>&1 &
SC=$!
$S train --target box --tag box_500_100k --steps 100000 --device cuda:0 > logs/ogv4_student_box.log 2>&1 &
SB=$!
wait $SC $SB
for t in cos_500_100k box_500_100k; do $S compare --tag $t > logs/ogv4_student_compare_$t.log 2>&1; done
$S select cos_500_100k box_500_100k > logs/ogv4_student_select.log 2>&1 || { say "select failed"; exit 1; }
TAG=$(tail -n 1 logs/ogv4_student_select.log); say "4. student $TAG"; cat logs/ogv4_student_select.log
$S label --tag $TAG --min-run 2 --gap 40 --device cuda:0 > logs/ogv4_label.log 2>&1 || { say "label failed"; exit 1; }
EV=outputs/event_memory/g1_ogv4/student/$TAG/events_all_k2_G40.npz
[ -f $EV ] || { say "no $EV"; exit 1; }
say "5. waiting for P_ctx to free memory"; wait $CTX
train8 ogv4_sd3fm_ptxt_s0 --events $EV > logs/ogv4_ptxt_chain.log 2>&1 &
train8 ogv4_sd3fm_pkeyframes_s0 --events $EV --key-frames > logs/ogv4_pkf_chain.log 2>&1 &
wait
say "all done"
