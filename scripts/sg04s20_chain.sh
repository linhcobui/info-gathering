#!/usr/bin/env bash
# 2026-11-13 shell-game Qwen G1 at 20 fps (every frame; user: "maybe increase fps? try again"). Same prompts, same
# discovery / selection / training episodes as the 8 fps run (episodes.json copied from g1_sg04s). Every shell-game
# episode is <= 3.8 s, so --part-s 4 still gives one part per episode (only sizes vLLM's vision-encoder profile).
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Answer cap 3000 (default 1000): at 20 fps Qwen lists more events and 81 of 250 answers were cut off mid-JSON at
# 1000 tokens (empty logs). Those episodes were moved to annotate_cut1000/ and are redone; answers that fit in 1000
# tokens are unchanged by a larger cap, so the kept ones need no redo.
G="pixi run -e vllm python scripts/event_memory_g1.py --dataset sg04s20"
[ -f outputs/event_memory/g1_sg04s_20fps/schema.json ] || {
say "discover"; $G discover --part-s 4 > logs/sg04s20_g1_discover.log 2>&1 || { say "discover failed"; exit 1; }
say "consolidate"; $G consolidate > logs/sg04s20_g1_consolidate.log 2>&1 || { say "consolidate failed"; exit 1; }; }
say "annotate (50 selection episodes)"; $G annotate --split annotate --gpu-mem 0.85 --max-num-seqs 25 --answer-tokens 3000 > logs/sg04s20_g1_annotate_sel_a3000.log 2>&1 || { say "annotate failed"; exit 1; }
say "annotate 0-499"; $G annotate --range 0-499 --chunk 100 --gpu-mem 0.85 --max-num-seqs 25 --answer-tokens 3000 > logs/sg04s20_g1_annotate_0_499_a3000.log 2>&1 || { say "annotate failed"; exit 1; }
say "done"
