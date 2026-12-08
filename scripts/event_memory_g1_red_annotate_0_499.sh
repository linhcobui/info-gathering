#!/usr/bin/env bash
# G1 red: Qwen causal annotation of training episodes 0-499 into annotate/ (skips the ones already there: 262, 405),
# for the student. Same settings as the 50-episode run; chunks of 100 episodes. Then score vs truth.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date '+%F %T')] annotate 0-499 (gpu-mem 0.85, 25 seqs)"
pixi run -e vllm python scripts/event_memory_g1.py annotate --range 0-499 --chunk 100 --gpu-mem 0.85 --max-num-seqs 25 > logs/event_memory_g1red_annotate_0_499.log 2>&1
echo "[$(date '+%F %T')] score"
pixi run -e vllm python scripts/event_memory_g1.py score > logs/event_memory_g1red_score_548.log 2>&1
echo "[$(date '+%F %T')] done"
