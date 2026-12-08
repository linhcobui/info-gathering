#!/usr/bin/env bash
# G1 red: Qwen causal annotation of the 50 held-out episodes (4500-4999), the student's test set; then score vs truth.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date '+%F %T')] annotate eval (gpu-mem 0.85, 25 seqs)"
pixi run -e vllm python scripts/event_memory_g1.py annotate --split eval --gpu-mem 0.85 --max-num-seqs 25 > logs/event_memory_g1red_annotate_eval.log 2>&1
echo "[$(date '+%F %T')] score"
pixi run -e vllm python scripts/event_memory_g1.py score --dir annotate_eval > logs/event_memory_g1red_score_eval.log 2>&1
echo "[$(date '+%F %T')] done"
