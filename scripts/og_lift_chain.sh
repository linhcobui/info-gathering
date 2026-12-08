#!/usr/bin/env bash
# FT2 / ORACLE2 (docs/OGBAR_B_OBJECTIVE.md, 2026-11-23): the FT and ORACLE recipes with half of every batch drawn from
# windows whose 16 predicted frames hold a lift onset (detected from the actions: scripts/add_lift_onsets_og.py), so
# the moments where c matters stop being ~2 % of the flow loss.
#   FT2      ogv4_sd3fm_preward_ft_posterior_lift_s0   4090
#   ORACLE2  ogv4_sd3fm_oracle_cview_lift_s0           3060 Ti (DIAGNOSTIC, privileged memory)
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
COMMON="--cache data/cache/ogbar_v4_train_sd3_64px.zarr --holdout-last 500 --n-history 8 --horizon 16 --temporal-rope \
  --batch-size 128 --steps 50000 --lr 1e-4 --validate-every 4000 --lift-key lift_onset --lift-frac 0.5 \
  --init-wm-from logdir/sd3fm/ogv4_sd3fm_h8f16_s0/final_ema.pt"
evals() {  # $1 run dir, $2 device
  for args in "" "--probes first" "--control"; do
    pixi run python scripts/ogbar_recall_eval.py --run $1 --device $2 --batch 8 $args \
      > logs/axes_og_$(basename $1)_$(echo "x$args" | tr -dc 'a-z').log 2>&1; say "recall eval $(basename $1) '$args' exit $?"
  done
}
(
  R=ogv4_sd3fm_preward_ft_posterior_lift_s0
  pixi run python scripts/train_sd3fm.py $COMMON --run-name $R --grad-accum 4 --device cuda:0 --vram-limit-gb 20 \
    --smt-finetune logdir/smt_sd3/ogv4k5_smt_reward_unif0p1_s0 --smt-memory posterior --coef-post 1 --coef-unif 0.1 \
    --smt-cache data/cache/ogbar_v4_k5_sd3_64px.zarr --smt-frameskip 5 > logs/$R.log 2>&1 || { say "$R failed"; exit 1; }
  say "$R trained"
  pixi run python scripts/export_smtft_og.py logdir/sd3fm/$R --device cuda:0 > logs/export_$R.log 2>&1 || { say "export failed"; exit 1; }
  evals logdir/sd3fm/${R}_frozen cuda:0
) &
(
  R=ogv4_sd3fm_oracle_cview_lift_s0
  pixi run python scripts/train_sd3fm.py $COMMON --run-name $R --grad-accum 2 --device cuda:1 --vram-limit-gb 7.5 \
    --memory-key smt_z/oracle_cview > logs/$R.log 2>&1 || { say "$R failed"; exit 1; }
  say "$R trained"; evals logdir/sd3fm/$R cuda:1
) &
wait; say "all done"
