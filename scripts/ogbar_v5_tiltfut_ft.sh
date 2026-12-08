#!/bin/bash
# User 2026-12-04: fine-tune the v5 SMT teacher (512-d z) so its reward head regresses the signed bar tilt 2 s ahead
# (cache key tilt_fut8, mse; replaces the seated BCE). Same architecture as ogv5k5_smt_reward_unif0_fpd128l2k8_s0.
# The base reward head (seated BCE logit) is zeroed in final_rewardhead0.pt: loaded as is, its logits gave MSE ~440 at step 0 and wrecked the shared decoder.
cd /home/linhco/info-gathering
export OGBAR_VER=v5
pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v5_k5_sd3_64px.zarr --run-name ogv5k5_smt_tiltfut8_ft_s0 \
  --init-from logdir/smt_sd3/ogv5k5_smt_reward_unif0_fpd128l2k8_s0/final_rewardhead0.pt --holdout-last 500 \
  --d-model 512 --n-heads 8 --encoder-depth 8 --decoder-depth 2 --posterior-depth 8 --checkpoint-activations \
  --coef-unif 0 --coef-post 1 --target future --coef-reward 1 --reward-key tilt_fut8 --reward-loss mse --reward-trunk shared \
  --dec-chunk 8 --dec-frame framepool --dec-d 128 --dec-mem 8 \
  --batch-size 128 --grad-accum 4 --steps 8000 --lr 1e-4 --warmup-steps 200 --validate-every 1000 --keep-every 2000 \
  --vram-limit-gb 12 --precision bf16 --device cuda:0 --wandb
