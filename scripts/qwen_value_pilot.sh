#!/bin/bash
# Pilot of scripts/qwen_value_sg.py: 3 prompt variants x 40 questions (2 per swaps x outcome cell, real + spliced)
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
for v in task_track task_predict generic; do
  pixi run -e vllm python scripts/qwen_value_sg.py --variant $v --n-per-cell 2 2>&1 | grep -v -i "warn" | tail -5
done
