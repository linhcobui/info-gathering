#!/usr/bin/env bash
# G1 red: causal annotation only (first try at --gpu-mem 0.95 / 50 seqs died of OOM in the vision encoder).
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date '+%F %T')] annotate (gpu-mem 0.85, 25 seqs)"
pixi run -e vllm python scripts/event_memory_g1.py annotate --gpu-mem 0.85 --max-num-seqs 25 > logs/event_memory_g1red_annotate.log 2>&1
echo "[$(date '+%F %T')] score"
pixi run -e vllm python scripts/event_memory_g1.py score > logs/event_memory_g1red_score.log 2>&1
echo "[$(date '+%F %T')] done"
