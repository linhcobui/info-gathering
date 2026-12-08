#!/bin/bash
# vLLM OpenAI server for the Keyframe baseline (scripts/keyframe_vlm.py): Qwen3.5-9B (FP8, non-thinking per request) on :8011.
# GPU 0 (4090) is shared: QUANT=fp8 (default) fits next to another user's ~13.5 GB job; QUANT=none = bf16 (paper weights,
# needs ~21 GB free). One image per request, short prompts -> small context.
GPU=${GPU:-0}; MEM=${MEM:-0.45}; QUANT=${QUANT:-fp8}; OFFLOAD=${OFFLOAD:-0}
# FP8 Qwen3.5-9B weights take ~11 GiB; OFFLOAD=3 keeps 3 GiB of them in CPU RAM (slower, fits in ~10.6 GiB)
Q=(); [ "$QUANT" != none ] && Q=(--quantization "$QUANT")
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0
exec pixi run -e vllm vllm serve Qwen/Qwen3.5-9B --port 8011 --dtype bfloat16 "${Q[@]}" \
  --max-model-len 2048 --cpu-offload-gb "$OFFLOAD" --max-num-seqs "${SEQS:-24}" --gpu-memory-utilization "$MEM" --seed 0 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' --enable-prefix-caching
