#!/usr/bin/env bash
# The recall-eval tail of scripts/dc_pkf_chain.sh, run on its own (2026-11-17: the chain was stopped after the
# control finished so P_SMT could take the 4090; these evals moved to the 3060 Ti). Usage: scripts/dc_pkf_evals.sh cuda:1
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEV=${1:-cuda:1}
say() { echo "[$(date '+%F %T')] $*"; }
RUN=dcv3red_sd3fm_pkeyframes_fu_frame_ft50k_s0
CT=dcv3red_sd3fm_pkeyframes_cont50k_s0
for r in $RUN $CT; do
  pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$r --device $DEV \
    > logs/recall_$r.log 2>&1; say "$r held-out eval exit $?"
  for rng in "0 249 seen" "250 499 seen_b"; do
    set -- $rng
    pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$r --device $DEV --first $1 --last $2 \
      --out figures/drawercube_recall/$3 > logs/recall_${r}_$3.log 2>&1; say "$r $3 eval exit $?"
  done
done
say done
