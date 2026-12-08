#!/usr/bin/env bash
# Control for the triplet run (docs/TRIPLETLOSS_TESTS.md section 8): the same posterior fine-tune, started from
# P_z->future+reward WITHOUT the triplet loss (sg04s_smt_reward_unif0p1_s0), then the three evals.
# Usage: scripts/smtft_reward_sg04s_chain.sh DEVICE
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:1}
say() { echo "[$(date '+%F %T')] $*"; }
WM=sg04s_sd3fm_preward_ft_posterior_s0
say "fine-tune $WM on $DEV"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr \
  --smt-finetune logdir/smt_sd3/sg04s_smt_reward_unif0p1_s0 --smt-memory posterior --coef-post 1.0 --coef-unif 0.1 \
  --run-name $WM --batch-size 128 --grad-accum 4 --steps 60000 --validate-every 4000 --device $DEV \
  > logs/$WM.log 2>&1 || { say "fine-tune failed"; exit 1; }
for st in v2 lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
