#!/usr/bin/env bash
# 2026-11-19 P_states G1 on the shell game 0-4 at 20 fps (docs/ABLATIONS.md §12), with the SAME episodes as the
# narration (P_txt) run g1_sg04s_20fps (user: "same number of episodes for narration"): 50 discovery episodes,
# 50 selection episodes + training episodes 0-499 annotated (549 distinct). Same settings as scripts/sg04s20_chain.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G="pixi run -e vllm python scripts/state_memory_g1.py --dataset sg04s20"
D=outputs/state_memory/g1_sg04s_20fps
say "split";  $G split > logs/pstates_sg04s20_split.log 2>&1 || { say "split failed"; exit 1; }
[ -f $D/states.json ] || {
say "discover"; $G discover --part-s 4 > logs/pstates_sg04s20_discover.log 2>&1 || { say "discover failed"; exit 1; }
say "consolidate"; $G consolidate > logs/pstates_sg04s20_consolidate.log 2>&1 || { say "consolidate failed"; exit 1; }; }
say "annotate (50 selection episodes)"; $G annotate --gpu-mem 0.85 --max-num-seqs 25 > logs/pstates_sg04s20_annotate_sel.log 2>&1 || { say "annotate failed"; exit 1; }
say "annotate 0-499"; $G annotate --range 0-499 --chunk 100 --gpu-mem 0.85 --max-num-seqs 25 > logs/pstates_sg04s20_annotate_0_499.log 2>&1 || { say "annotate failed"; exit 1; }
say "export"; $G export > logs/pstates_sg04s20_export.log 2>&1
say "done"
