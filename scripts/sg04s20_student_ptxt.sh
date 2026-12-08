#!/usr/bin/env bash
# 2026-11-13 shell game, after the 20 fps Qwen labels (outputs/event_memory/g1_sg04s_20fps): distil the student on
# episodes 0-499 (raised-cosine and 3-frame-box targets, 100k steps each, as on drawercube), pick by val F1 vs Qwen on
# the 50 selection episodes, label the training store and the eval-v2 store with min run 2, no gap, no UniMem
# repeat rule (user 2026-11-13), then train P_txt for 60k steps (= where P_ctx sg04s_sd3fm_h8f16_s0 was stopped).
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
S="pixi run python scripts/event_memory_student.py --dataset sg04s20"
for t in cos box; do
  say "train student ${t}_500_100k"
  $S train --target $t --tag ${t}_500_100k --steps 100000 --device cuda:0 > logs/sg04s20_student_${t}.log 2>&1 || { say "train $t failed"; exit 1; }
  $S compare --tag ${t}_500_100k > logs/sg04s20_student_compare_${t}.log 2>&1 || { say "compare $t failed"; exit 1; }
done
$S select cos_500_100k box_500_100k > logs/sg04s20_student_select.log 2>&1 || { say "select failed"; exit 1; }
TAG=$(tail -n 1 logs/sg04s20_student_select.log); say "selected $TAG"; cat logs/sg04s20_student_select.log
$S label --tag $TAG --min-run 2 --gap 0 --no-unimem --device cuda:0 > logs/sg04s20_label_train.log 2>&1 || { say "label train failed"; exit 1; }
$S label --tag $TAG --min-run 2 --gap 0 --no-unimem --device cuda:0 --cache data/cache/shellgame_eval_v2_sd3_64px.zarr > logs/sg04s20_label_eval.log 2>&1 || { say "label eval failed"; exit 1; }
EV=outputs/event_memory/g1_sg04s_20fps/student/$TAG/events_all_k2_G0_rep.npz
say "launch P_txt sg04s_sd3fm_ptxt_s0 with $EV"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --holdout-last 0 \
  --events $EV --batch-size 128 --steps 60000 --validate-every 4000 --device cuda:0 \
  --run-name sg04s_sd3fm_ptxt_s0 > logs/sg04s_sd3fm_ptxt_s0.log 2>&1
say "P_txt exited with $?"
