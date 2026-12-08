#!/bin/bash
# Full run of the best pilot prompt (task_still: slow motion + "which cup stays still"), all 160 questions, 2 seeds
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
pixi run -e vllm python scripts/qwen_value_sg.py --variant task_still --think 8000 --seed 0 2>&1 | grep -E --line-buffered "done|chunk|Traceback|Error|Killed"
pixi run -e vllm python scripts/qwen_value_sg.py --variant task_still --think 8000 --seed 1 --tag _s1 2>&1 | grep -E --line-buffered "done|chunk|Traceback|Error|Killed"
