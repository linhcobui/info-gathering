#!/usr/bin/env bash
# DIAGNOSTIC (privileged): ceiling of a memory of c for the OGBar tilt recall eval with the FT recipe. Memory = the true
# [c_view, |c|] per frame (scripts/add_oracle_com_memory_og.py); WM backbone from P_ctx 200k; 50k x 128, lr 1e-4 (the
# same recipe as ogv4_sd3fm_preward_ft_posterior_s0). 4090, alongside FT. Then the tilt recall evals.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
R=ogv4_sd3fm_oracle_cview_ft50k_s0
say "training $R"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --run-name $R --holdout-last 500 \
  --n-history 8 --horizon 16 --temporal-rope --batch-size 128 --steps 50000 --lr 1e-4 --validate-every 4000 \
  --device cuda:0 --vram-limit-gb 8 --memory-key smt_z/oracle_cview \
  --init-wm-from logdir/sd3fm/ogv4_sd3fm_h8f16_s0/final_ema.pt > logs/$R.log 2>&1 || { say "training failed"; exit 1; }
for args in "" "--probes first" "--control"; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$R --device cuda:0 $args \
    > logs/axes_og_${R}_$(echo "x$args" | tr -dc 'a-z').log 2>&1; say "recall eval '$args' exit $?"
done
say done
