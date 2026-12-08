#!/bin/bash
# Score one checkpoint exactly like the anneals' starting point (step-0 validation of an --init-from run with the
# Gaussian memory added at sigma0 = 0.5, same 2,048 shuffled monitor anchors). Usage: rate_score_ckpt.sh <ckpt> <name>
cd /home/linhco/info-gathering
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --run-name $2 \
  --monitor-episodes 6700:7200 --target future --coef-unif 0.1 --coef-reward 1.0 --init-from $1 \
  --memory gauss --logvar-init -1.386294 --adapter --rate mc --rate-sigma 0.5 --lam-mode stairs --lam0 1.56796e-07 \
  --stage-start 6000 --stage-steps 1500 --n-stages 16 --unif-ramp 0:5000 --dec-freeze 0:5000 --val-shuffle \
  --steps 0 --validate-every 1500 --seed 0 --no-wandb --device cuda:0 2>&1 | grep -v -i warn | grep -E '"step"|Error|Trace'
