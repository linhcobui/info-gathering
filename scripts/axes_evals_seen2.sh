#!/usr/bin/env bash
# 2026-11-16: second half of the 'seen' (training-episode) evals for the generalisation axis: episodes 250-499, so
# seen = training episodes 0-499 (500, as many as the held-out 4500-4999). Waits for scripts/axes_evals.sh on the
# same GPU first.  bash scripts/axes_evals_seen2.sh gpu0|gpu1
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "axes_evals.sh $1" > /dev/null; do sleep 60; done
og() {
  local r=$1 d=$2
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device $d --first 250 --last 499 \
    --out figures/ogbar_recall/seen_b > logs/axes_og_seen_b_$r.log 2>&1; say "og seen_b $r exit $?"
}
dc() {
  local r=$1 d=$2
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$r --device $d --first 250 --last 499 \
    --out figures/drawercube_recall/seen_b > logs/axes_dc_seen_b_$r.log 2>&1; say "dc seen_b $r exit $?"
}
case $1 in
gpu0)
  for r in ogv4_sd3fm_h8f16_s0 ogv4_sd3fm_ptxt_s0 ogv4_sd3fm_pkeyframes_s0 ogv4_sd3fm_ptxt_fu_frame_ft50k_s0 \
           ogv4_sd3fm_ptxt_cont50k_s0; do og $r cuda:0; done
  for r in dcv3red_sd3fm_h8f16_s0 dcv3red_sd3fm_ptxt_s0 dcv3red_sd3fm_pkeyframes_s0 \
           dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0 dcv3red_sd3fm_ptxt_cont50k_s0 dcv3red_sd3fm_full_c32_s0; do dc $r cuda:0; done
  ;;
gpu1)
  og ogv4_sd3fm_full_c32_s0 cuda:1
  ;;
esac
say done
