#!/usr/bin/env bash
# G1 on the red-only store, after discovery: consolidate -> annotate (detached; survives the Claude session).
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
echo "[$(date '+%F %T')] consolidate"
pixi run -e vllm python scripts/event_memory_g1.py consolidate > logs/event_memory_g1red_consolidate.log 2>&1
echo "[$(date '+%F %T')] annotate"
pixi run -e vllm python scripts/event_memory_g1.py annotate > logs/event_memory_g1red_annotate.log 2>&1
echo "[$(date '+%F %T')] done"
