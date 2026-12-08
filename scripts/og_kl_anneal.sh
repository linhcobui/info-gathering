#!/bin/bash
# KL annealing (docs/KL_ANNEAL_METHOD.md) on the OGBar v5 SMT teacher that the 8-d bottleneck b came from
# (ogv5k5_smt_reward_unif0_fpd128l2k8_s0), user ask 2026-12-05: "train to get a latent z as good as b".
# Calibration logdir/smt_sd3/rate_calib_ogv5.json (monitor = training eps 4000:4500, D only: OGBar has no reveal frames):
# sigma0 0.125, beta0 1.72e-6. 18 stages x 1500 steps (2 more than the shell game: KL starts at ~1070 nats, not 418).
# Validation on training episodes only (--val-monitor; OGBar rule: no held-out metrics).
cd "$(dirname "$0")/.."
R0=ogv5k5_smt_reward_unif0_fpd128l2k8_s0
pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v5_k5_sd3_64px.zarr --run-name ogv5_ra_gkl_s0 \
  --holdout-last 500 --monitor-episodes 4000:4500 --val-monitor --target future \
  --d-model 512 --n-heads 8 --encoder-depth 8 --decoder-depth 2 --posterior-depth 8 \
  --dec-frame framepool --dec-d 128 --dec-mem 8 --dec-chunk 8 --coef-unif 0 --coef-reward 1.0 --reward-key reward --reward-loss bce \
  --init-from logdir/smt_sd3/$R0/final.pt \
  --memory gauss --logvar-init -4.158883 --adapter --rate kl \
  --lam-mode stairs --lam0 1.7204926e-06 --lam-factor 2 --stage-start 6000 --stage-steps 1500 --n-stages 18 \
  --dec-freeze 0:5000 --val-shuffle --validate-every 1500 \
  --save-stages teacher --steps 33000 --batch-size 128 --checkpoint-activations --seed 0 --device cuda:0 --no-wandb
