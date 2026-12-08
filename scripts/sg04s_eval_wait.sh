#!/usr/bin/env bash
# 2026-11-13: score P_ctx (0-4), P_txt (0-4) and P_{inf, ctx=h_t} (0-3) on the eval-wait store (equal n per xi_min bin),
# plus P_txt on eval v2 0-4 (same episodes as the earlier P_ctx / P_inf runs).
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E="pixi run python scripts/eval_shellgame_sd3.py"
$E --run logdir/sd3fm/sg04s_sd3fm_h8f16_s0 --checkpoint ema_060k.pt --store wait04 --max-swaps 4 --device cuda:1 > logs/eval_wait04_pctx.log 2>&1 &
$E --run logdir/sd3fm/sg04s_sd3fm_ptxt_s0 --store wait04 --max-swaps 4 --events outputs/event_memory/g1_sg04s_20fps/student/cos_500_100k/events_shellgame_eval_wait04_k2_G0_rep.npz --device cuda:0 > logs/eval_wait04_ptxt.log 2>&1
$E --run logdir/sd3fm/sg3_sd3fm_full_s0 --store wait04 --max-swaps 4 --device cuda:0 > logs/eval_wait04_full.log 2>&1
$E --run logdir/sd3fm/sg04s_sd3fm_ptxt_s0 --store v2 --max-swaps 4 --events outputs/event_memory/g1_sg04s_20fps/student/cos_500_100k/events_shellgame_eval_v2_k2_G0_rep.npz --device cuda:0 > logs/eval_v2n04_ptxt.log 2>&1
wait
for f in logs/eval_wait04_pctx.log logs/eval_wait04_ptxt.log logs/eval_wait04_full.log logs/eval_v2n04_ptxt.log; do echo $f; tail -n 1 $f; done
