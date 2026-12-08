#!/usr/bin/env bash
# P_txt on OGBar v4 (docs/ABLATIONS.md §9): Qwen split -> vocabulary discovery (50 random training episodes) ->
# consolidate into one schema. Same prompts and settings as v3red. 4090. Then the user checks the schema's format.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G="pixi run -e vllm python scripts/event_memory_g1.py --dataset ogv4"
echo "[$(date '+%F %T')] split";       $G split > logs/event_memory_ogv4_split.log 2>&1
echo "[$(date '+%F %T')] discover";    $G discover > logs/event_memory_ogv4_discover.log 2>&1
echo "[$(date '+%F %T')] consolidate"; $G consolidate > logs/event_memory_ogv4_consolidate.log 2>&1
echo "[$(date '+%F %T')] done"
