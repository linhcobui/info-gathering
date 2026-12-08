#!/usr/bin/env bash
# OGBar: SMT (P_z->future + reward, k5) fine-tuned with the flow-matching WM through the posterior (user 2026-11-22;
# IMPRINT-style, as sg04s_sd3fm_preward_ft_posterior_s0). The WM must imagine 16 unseen raw frames, so a lift in the
# horizon needs the tilt direction (c) from memory: a gradient the SMT decoder (fed the future frames) never gave.
#   memory of a window ending at raw frame r = f_post(z_{j-1}, x_j, a_{j-1}), j = r // 5 (k5 SMT steps, frames <= r)
#   WM backbone initialised from P_ctx (ogv4_sd3fm_h8f16_s0, 200k); memory layers zero-init; 50k x 128 (the cont50k
#   precedent), lr 1e-4, post 1, uniformity 0.1.
# Then export (memory -> raw cache, frozen-memory copy of the WM) and the tilt recall evals.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
R=ogv4_sd3fm_preward_ft_posterior_s0; SMT=logdir/smt_sd3/ogv4k5_smt_reward_unif0p1_s0
until grep -q "all done" logs/og_horizon_chain.log; do sleep 60; done
say "training $R"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --run-name $R --holdout-last 500 \
  --n-history 8 --horizon 16 --temporal-rope --batch-size 128 --grad-accum 4 --steps 50000 --lr 1e-4 \
  --validate-every 4000 --device cuda:0 --vram-limit-gb 20 \
  --smt-finetune $SMT --smt-memory posterior --coef-post 1 --coef-unif 0.1 \
  --smt-cache data/cache/ogbar_v4_k5_sd3_64px.zarr --smt-frameskip 5 \
  --init-wm-from logdir/sd3fm/ogv4_sd3fm_h8f16_s0/final_ema.pt > logs/$R.log 2>&1 || { say "training failed"; exit 1; }
say "export"
pixi run python scripts/export_smtft_og.py logdir/sd3fm/$R --device cuda:0 > logs/export_$R.log 2>&1 || { say "export failed"; exit 1; }
for args in "" "--probes first" "--control"; do
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/${R}_frozen --device cuda:0 $args \
    > logs/axes_og_${R}_$(echo "x$args" | tr -dc 'a-z').log 2>&1; say "recall eval '$args' exit $?"
done
say done
