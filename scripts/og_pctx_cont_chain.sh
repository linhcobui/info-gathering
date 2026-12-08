#!/usr/bin/env bash
# Control for ogv4_sd3fm_preward_ft_posterior_s0: P_ctx (ogv4_sd3fm_h8f16_s0, 200k) continued 50k x 128 with the same
# lr, no memory, so both have 250k steps. 3060 Ti, after run C. Then the tilt recall evals.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
R=ogv4_sd3fm_h8f16_cont50k_s0
until grep -q "C done" logs/og_dec2_run.log; do sleep 60; done
say "training $R"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --run-name $R --holdout-last 500 \
  --n-history 8 --horizon 16 --temporal-rope --batch-size 128 --grad-accum 2 --steps 50000 --lr 1e-4 \
  --validate-every 4000 --device cuda:1 --vram-limit-gb 7.5 \
  --init-from logdir/sd3fm/ogv4_sd3fm_h8f16_s0/latest.pt > logs/$R.log 2>&1 || { say "training failed"; exit 1; }
for args in "" "--probes first" "--control"; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$R --device cuda:1 $args \
    > logs/axes_og_${R}_$(echo "x$args" | tr -dc 'a-z').log 2>&1; say "recall eval '$args' exit $?"
done
say done
