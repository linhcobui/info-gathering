#!/usr/bin/env bash
# 2026-11-13 shell-game P_txt pipeline, part 1 (user go): after the store, caches and 512 px mp4s exist,
#   - P_ctx (8-frame SD3-FM, no memory) on the 3060 Ti, monitored (user: probably needs fewer than 200k steps)
#   - Qwen G1 with the drawercube prompts and settings (8 fps): discover (50) -> consolidate -> annotate the 50
#     'annotate' episodes (student model selection) and episodes 0-499 (student training)
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
until grep -q "\] done" logs/shellgame04s_data_chain.log 2>/dev/null; do sleep 60; done
until grep -q "^done:" logs/shellgame04s_mp4.log 2>/dev/null; do sleep 30; done
say "data ready: $(ls data/shellgame_train04s_512px | wc -l) mp4s"
say "launch P_ctx sg04s_sd3fm_h8f16_s0 on cuda:1"
setsid nohup pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --holdout-last 0 \
  --batch-size 128 --steps 200000 --validate-every 4000 --device cuda:1 --vram-limit-gb 6.5 \
  --run-name sg04s_sd3fm_h8f16_s0 > logs/sg04s_sd3fm_h8f16_s0.log 2>&1 < /dev/null &
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G="pixi run -e vllm python scripts/event_memory_g1.py --dataset sg04s"
say "discover"; $G discover > logs/sg04s_g1_discover.log 2>&1 || { say "discover failed"; exit 1; }
say "consolidate"; $G consolidate > logs/sg04s_g1_consolidate.log 2>&1 || { say "consolidate failed"; exit 1; }
say "annotate (50 selection episodes)"; $G annotate --split annotate --gpu-mem 0.85 --max-num-seqs 25 > logs/sg04s_g1_annotate_sel.log 2>&1 || { say "annotate failed"; exit 1; }
say "annotate 0-499"; $G annotate --range 0-499 --chunk 100 --gpu-mem 0.85 --max-num-seqs 25 > logs/sg04s_g1_annotate_0_499.log 2>&1 || { say "annotate failed"; exit 1; }
say "done"
