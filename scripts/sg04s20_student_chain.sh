#!/usr/bin/env bash
# 2026-11-13 shell game, 20 fps Qwen labels: same student recipe as drawercube v3red (MLP 3x512, 8 SD3 latents +
# actions, weighted CE null 0.02; raised-cosine W=0.5 s and 3-frame box; 500 eps 0-499, 100k steps). Selection: val
# F1 vs Qwen on the 50 selection episodes (no truth). compare --tol 0.5 s (episodes are <= 3.8 s, so drawercube's 2 s
# would ignore timing). Labels the training store and the eval-v2 SD3 cache with two write rules: k2 G40 (drawercube)
# and k2 G0 (a 40-frame gap is half a shell-game episode and would drop a repeated pair swap). Stops before P_txt.
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
until grep -q "\] done\|failed" logs/sg04s20_chain.log; do sleep 60; done
grep -q failed logs/sg04s20_chain.log && { say "annotation failed"; exit 1; }
S="pixi run python scripts/event_memory_student.py --dataset sg04s20"
say "train students (cos on cuda:0, box on cuda:1)"
$S train --target cos --tag cos_500_100k --steps 100000 --device cuda:0 > logs/sg04s20_student_cos.log 2>&1 &
$S train --target box --tag box_500_100k --steps 100000 --device cuda:1 > logs/sg04s20_student_box.log 2>&1 &
wait
for t in cos_500_100k box_500_100k; do $S compare --tag $t --tol 0.5 > logs/sg04s20_student_compare_$t.log 2>&1; done
$S select cos_500_100k box_500_100k | tee logs/sg04s20_student_select.log
BEST=$(tail -1 logs/sg04s20_student_select.log)
say "best student $BEST; labelling"
for G in 40 0; do
  $S label --tag $BEST --min-run 2 --gap $G > logs/sg04s20_label_train_G$G.log 2>&1
  $S label --tag $BEST --min-run 2 --gap $G --cache data/cache/shellgame_eval_v2_sd3_64px.zarr > logs/sg04s20_label_eval_G$G.log 2>&1
done
ls -la outputs/event_memory/g1_sg04s_20fps/student/$BEST/
say "done"
