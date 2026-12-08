#!/usr/bin/env bash
# press_button DP + memory (docs/PRESS_BUTTON.md §5.4), after dp_imprint_s0 finishes training:
#   1. sim eval of the imprint DP with its EMA encoder over the history (30 seeds, official protocol)
#   2. if it is bad (success < 50 %; user 2026-12-08): freeze that fine-tuned encoder, DMT a GRU updater on it
#      (pb_dmt, as stage 09), and eval the same DP head fed the carried b_t (30 seeds)
#   nohup bash scripts/dp_chain.sh > outputs/pb_dp/chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
DP=dp_imprint_s0; O=outputs/pb_dp/$DP
log() { echo "[$(date '+%F %T')] $*"; }
until grep -q "^done" $O/train.log; do grep -q Traceback $O/train.log && { log "training FAILED"; exit 1; }; sleep 60; done
log "training done"
cd submodules/rmbench
CUDA_VISIBLE_DEVICES=0 pixi run -e rmbench python ../../scripts/dp_mem_eval.py --dp $DP --n 30 \
  --video ../../$O/videos --out ../../$O/eval_encoder.json > ../../$O/eval_encoder.log 2>&1 || log "eval encoder FAILED"
cd ../..
S=$(python3 -c "import json;r=json.load(open('$O/eval_encoder.json'));print(sum(x['success'] for x in r),len(r))")
log "eval encoder: $S"
read ns nt <<< "$S"
if [ "$nt" -gt 0 ] && [ $((2 * ns)) -ge "$nt" ]; then log "success >= 50 %: DMT step skipped"; exit 0; fi
pixi run python scripts/dp_export_encoder.py --dp $DP || { log "export FAILED"; exit 1; }
R=pb_klh48sv_s0_$DP
pixi run python scripts/pb_dmt.py --run $R --stage ft --device cuda:0 > outputs/pb_mem/$R/dmt_ft.log 2>&1 \
  || { log "DMT FAILED"; exit 1; }
log "DMT done: $(cat outputs/pb_mem/$R/dmt_ft/eval.json | tr -d '\n ' | cut -c1-200)"
cd submodules/rmbench
CUDA_VISIBLE_DEVICES=0 pixi run -e rmbench python ../../scripts/dp_mem_eval.py --dp $DP --n 30 \
  --updater outputs/pb_mem/$R/dmt_ft/updater.pt --video ../../$O/videos_dmt \
  --out ../../$O/eval_carried.json > ../../$O/eval_carried.log 2>&1 || log "eval carried FAILED"
cd ../..
log "eval carried: $(python3 -c "import json;r=json.load(open('$O/eval_carried.json'));print(sum(x['success'] for x in r),'/',len(r))")"
log "all done"
