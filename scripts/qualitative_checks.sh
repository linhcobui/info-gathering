#!/usr/bin/env bash
# 2026-11-16: imagined rollouts of every memory model on 4 held-out episodes per env (4 noise draws each), dumped as
# frames for scripts/qualitative_checks.py -> figures/qualitative_checks/<env>/.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=${DEVICE:-cuda:0}
Q=figures/qualitative_checks
say() { echo "[$(date '+%F %T')] $*"; }
for r in dcv3red_sd3fm_h8f16_s0 dcv3red_sd3fm_full_c32_s0 dcv3red_sd3fm_ptxt_s0 dcv3red_sd3fm_pkeyframes_s0 \
         dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0 dcv3red_sd3fm_ptxt_cont50k_s0; do
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$r --device $D \
    --episodes 4501 4502 4504 4507 --save-video --batch-eps 4 --out $Q/cube-drawer > logs/qual_dc_$r.log 2>&1
  say "dc $r exit $?"
done
for r in ogv4_sd3fm_h8f16_s0 ogv4_sd3fm_full_c32_s0 ogv4_sd3fm_ptxt_s0 ogv4_sd3fm_pkeyframes_s0 \
         ogv4_sd3fm_ptxt_fu_frame_ft50k_s0 ogv4_sd3fm_ptxt_cont50k_s0; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device $D --episodes 4501 4503 4508 4509 \
    --save-video --out $Q/unknown-com-bar > logs/qual_og_$r.log 2>&1
  say "og $r exit $?"
done
EV=outputs/event_memory/g1_sg04s_20fps/student/cos_500_100k/events_shellgame_eval_v2_k2_G0_rep.npz
for rc in sg04s_sd3fm_h8f16_s0:ema_060k.pt sg3_sd3fm_full_s0:final_ema.pt sg04s_sd3fm_ptxt_s0:final_ema.pt \
          sg04s_sd3fm_ptxt_fu_frame_ft50k_s0:final_ema.pt sg04s_sd3fm_ptxt_cont50k_s0:final_ema.pt; do
  r=${rc%%:*}; ck=${rc##*:}; E=""; [[ $r == *ptxt* ]] && E="--events $EV"
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck --store v2 --max-swaps 4 \
    --device $D --episodes 3,12,39,103 $E > logs/qual_sg_$r.log 2>&1
  say "sg $r exit $?"
done
say done
