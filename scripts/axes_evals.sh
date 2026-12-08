#!/usr/bin/env bash
# 2026-11-16: the extra evaluations behind the three-axes figures (scripts/plot_axes.py), no training.
#   bash scripts/axes_evals.sh gpu0   # 4090: OGBar first probes + seen episodes, drawercube seen episodes (fast models)
#   bash scripts/axes_evals.sh gpu1   # 3060 Ti: shell-game infer store (cache, student labels, evals) + wait04, then the
#                                     # slow whole-past (P_inf) evals
# Seen = training episodes 0-249 (generalisation axis: seen vs held-out); first = each held-out episode's first probe
# (inference axis: tilt before any earlier tilt was seen).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date '+%F %T')] $*"; }
OG="ogv4_sd3fm_h8f16_s0 ogv4_sd3fm_ptxt_s0 ogv4_sd3fm_pkeyframes_s0 ogv4_sd3fm_ptxt_fu_frame_ft50k_s0 ogv4_sd3fm_ptxt_cont50k_s0"
DC="dcv3red_sd3fm_h8f16_s0 dcv3red_sd3fm_ptxt_s0 dcv3red_sd3fm_pkeyframes_s0 dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0 dcv3red_sd3fm_ptxt_cont50k_s0"
og() {  # run device extra-args...
  local r=$1 d=$2; shift 2
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$r --device $d "$@" > logs/axes_og_${r}_$(echo "$*" | tr -dc 'a-z0-9').log 2>&1
  say "og $r $* exit $?"
}
dc() {
  local r=$1 d=$2
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$r --device $d --first 0 --last 249 \
    --out figures/drawercube_recall/seen > logs/axes_dc_seen_$r.log 2>&1
  say "dc seen $r exit $?"
}
SGEV=outputs/event_memory/g1_sg04s_20fps/student/cos_500_100k
sg() {  # run checkpoint store device
  local r=$1 ck=$2 st=$3 d=$4 ev=""
  case $st in infer_a|infer_b) ev=$SGEV/events_shellgame_infer_k2_G0_rep.npz ;;
              wait04) ev=$SGEV/events_shellgame_eval_wait04_k2_G0_rep.npz ;; esac
  local E=""; [[ $r == *ptxt* ]] && E="--events $ev"
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$r --checkpoint $ck --store $st --max-swaps 4 \
    --device $d $E > logs/axes_sg_${r}_$st.log 2>&1
  say "sg $r $st exit $?"
}

case $1 in
gpu0)
  for r in $OG; do og $r cuda:0 --probes first; done
  for r in $OG; do og $r cuda:0 --first 0 --last 249 --out figures/ogbar_recall/seen; done
  for r in $DC; do dc $r cuda:0; done
  dc dcv3red_sd3fm_full_c32_s0 cuda:0
  ;;
gpu1)
  [ -f data/cache/shellgame_infer_sd3_64px.zarr/.zattrs ] || pixi run python scripts/cache_sd3_latents.py \
    --zarr data/shellgame_infer.zarr --device cuda:1 > logs/axes_infer_cache.log 2>&1
  say "infer cache exit $?"
  pixi run python scripts/event_memory_student.py --dataset sg04s20 label --tag cos_500_100k \
    --cache data/cache/shellgame_infer_sd3_64px.zarr --min-run 2 --gap 0 --no-unimem --device cuda:1 \
    > logs/axes_infer_label.log 2>&1
  say "infer labels exit $?"
  for st in wait04 infer_a infer_b; do
    for rc in sg04s_sd3fm_h8f16_s0:ema_060k.pt sg04s_sd3fm_ptxt_s0:final_ema.pt sg3_sd3fm_full_s0:final_ema.pt \
              sg04s_sd3fm_ptxt_fu_frame_ft50k_s0:final_ema.pt sg04s_sd3fm_ptxt_cont50k_s0:final_ema.pt; do
      r=${rc%%:*}; ck=${rc##*:}
      [ $st = wait04 ] && [ -f logdir/sd3fm/$r/eval_shellgame/wait04_k16/per_question.csv -o \
        -f logdir/sd3fm/$r/eval_shellgame/wait04_k16_ema_060k/per_question.csv ] && continue
      sg $r $ck $st cuda:1
    done
  done
  og ogv4_sd3fm_full_c32_s0 cuda:1 --probes first
  og ogv4_sd3fm_full_c32_s0 cuda:1 --first 0 --last 249 --out figures/ogbar_recall/seen
  ;;
esac
say done
