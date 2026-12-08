#!/usr/bin/env bash
# 2026-11-16: 8 imagined rollouts each for P_ctx and P_ctx=h_t, one episode per env (+ shell game 6/7/8 swaps), frames
# for scripts/exp1_rollouts.py -> figures/qualitative_checks/exp1/.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=${DEVICE:-cuda:0}; Q=figures/qualitative_checks/exp1
for r in dcv3red_sd3fm_h8f16_s0 dcv3red_sd3fm_full_c32_s0; do
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$r --device $D --episodes 4502 \
    --samples 8 --save-video --batch-eps 1 --out $Q/cube-drawer > logs/exp1roll_dc_$r.log 2>&1; echo "dc $r $?"
done
for r in ogv4_sd3fm_h8f16_s0 ogv4_sd3fm_full_c32_s0; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device $D --episodes 4501 --samples 8 \
    --save-video --out $Q/unknown-com-bar > logs/exp1roll_og_$r.log 2>&1; echo "og $r $?"
done
for rc in sg04s_sd3fm_h8f16_s0:ema_060k.pt sg3_sd3fm_full_s0:final_ema.pt; do
  r=${rc%%:*}; ck=${rc##*:}
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck --store v2 --max-swaps 8 \
    --device $D --episodes 231,295,359 > logs/exp1roll_sg_$r.log 2>&1; echo "sg $r $?"
done
