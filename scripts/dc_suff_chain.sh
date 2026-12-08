#!/usr/bin/env bash
# Cube-drawer (v3red, k5) future-sufficient z, overnight 2026-11-28 (user: "use everything that worked on CoM bar",
# predict a window of 20 frames, pooled decoder inputs, up-weight the drawer-opening frames).
# Recipe = OGBar A4 (ogv4k5_smt_reward_unif0_fpd128l2k8_s0): d 512, 8-layer teacher, FramePool decoder inputs,
# dec_d 128, 2 decoder layers, 8 memory tokens, unif 0, post 1, batch 128, lr 3e-4 constant after warmup; no reward
# (cube-drawer has none). Changes: dec_chunk 20 (each decoder token predicts the next 20 k5 frames = 100 raw frames)
# and the open-window loss weight 1 + alpha (scripts/add_open_weight_dc.py), alpha = 0 (control) / 10 / 30.
# First attempt (3 runs on the 4090, 22:00) died at the first validation (OOM: validation used the full batch; fixed
# in train_smt_sd3.py, now micro-batched). The 4090 is now shared with another user's 19.5 GB job, so this relaunch
# (23:30) runs ONE arm per call: dc_suff_chain.sh ALPHA DEVICE VRAM_GB. dec_horizon 100 tokens (x K 20 = 120 k5 steps
# ahead of t, longer than the longest hidden period + opening) cuts the decoder cost. Checkpoints every 2500 steps.
cd "$(dirname "$0")/.."
K5=data/cache/drawercube_v3red_k5_sd3_64px.zarr
common="--cache $K5 --holdout-last 500 --d-model 512 --n-heads 8 --encoder-depth 8 --decoder-depth 2 --posterior-depth 8
  --checkpoint-activations --target future --coef-unif 0 --coef-post 1 --dec-chunk 20 --dec-frame framepool --dec-d 128
  --dec-mem 8 --batch-size 128 --grad-accum 16 --steps 40000 --validate-every 1000 --val-anchors 2048
  --keep-every 2500 --dec-horizon 100"
for A in $1; do
  RUN=dcv3red_k5_smt_a4k20_w${A}_s0
  W=""; [ $A != 0 ] && W="--loss-weight-key loss_weight_open$A"
  echo "[$(date '+%F %T')] launch $RUN"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup pixi run python scripts/train_smt_sd3.py --run-name $RUN $common $W --device $2 --vram-limit-gb $3 > logs/$RUN.log 2>&1 &
done
wait
