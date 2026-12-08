#!/usr/bin/env bash
# FT2 alone (relaunch of the FT2 half of scripts/og_lift_chain.sh after it hit OOM next to a recall eval).
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "ogbar_recall_eval.py --run logdir/sd3fm/ogv4_sd3fm_h8f16_cont50k_s0" > /dev/null; do sleep 20; done
R=ogv4_sd3fm_preward_ft_posterior_lift_s0
rm -rf logdir/sd3fm/$R
say "training $R"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --holdout-last 500 --n-history 8 \
  --horizon 16 --temporal-rope --batch-size 128 --steps 50000 --lr 1e-4 --validate-every 4000 --lift-key lift_onset \
  --lift-frac 0.5 --init-wm-from logdir/sd3fm/ogv4_sd3fm_h8f16_s0/final_ema.pt --run-name $R --grad-accum 4 \
  --device cuda:0 --vram-limit-gb 20 --smt-finetune logdir/smt_sd3/ogv4k5_smt_reward_unif0p1_s0 --smt-memory posterior \
  --coef-post 1 --coef-unif 0.1 --smt-cache data/cache/ogbar_v4_k5_sd3_64px.zarr --smt-frameskip 5 \
  > logs/$R.log 2>&1 || { say "$R failed"; exit 1; }
say "$R trained"
pixi run python scripts/export_smtft_og.py logdir/sd3fm/$R --device cuda:0 > logs/export_$R.log 2>&1 || { say "export failed"; exit 1; }
for args in "" "--probes first" "--control"; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/${R}_frozen --device cuda:0 $args \
    > logs/axes_og_${R}_frozen_$(echo "x$args" | tr -dc 'a-z').log 2>&1; say "recall eval '$args' exit $?"
done
say done
