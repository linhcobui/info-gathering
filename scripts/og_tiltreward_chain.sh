#!/usr/bin/env bash
# OGBar sufficiency, controlled run #2 (user 2026-11-28): the baseline A4 SMT recipe
# (ogv4k5_smt_reward_unif0_fpd128l2k8_s0) with ONE change: the reward head regresses reward_tilt
# (+5 seated, minus |tilt| / 30 deg; scripts/add_tilt_reward_og.py) with squared error instead of BCE on success.
# No contrastive term (that run was stopped at 22k, user 2026-11-28). Trains on the 4090 (cuda:0, shared with another
# user's job), 40k steps keeping every 5k, and probes each kept checkpoint on cuda:1 (same probes, tag "tilt").
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
RUN=ogv4k5_smt_rewardtilt_unif0_fpd128l2k8_s0
R=logdir/smt_sd3/$RUN
echo "[$(date '+%F %T')] launching $RUN on cuda:0"
pixi run python scripts/train_smt_sd3.py --cache data/cache/ogbar_v4_k5_sd3_64px.zarr --run-name $RUN \
  --holdout-last 500 --d-model 512 --n-heads 8 --encoder-depth 8 --decoder-depth 2 --posterior-depth 8 \
  --checkpoint-activations --target future --coef-unif 0 --coef-post 1 --coef-reward 1 \
  --reward-key reward_tilt --reward-loss mse --dec-chunk 8 --dec-frame framepool --dec-d 128 --dec-mem 8 \
  --batch-size 128 --grad-accum 4 --steps 40000 --validate-every 1000 --val-anchors 2048 --device cuda:0 \
  --vram-limit-gb 12 --keep-every 5000 > logs/$RUN.log 2>&1 &
TP=$!
for S in 5000 10000 15000 20000 25000 30000 35000 40000; do
  until [ -f $R/step_$S.pt ]; do
    kill -0 $TP 2>/dev/null || { [ -f $R/step_$S.pt ] || { echo "training gone before step $S"; exit 1; }; }
    sleep 60
  done
  sleep 30
  pixi run python scripts/probe_suff_og.py $R/step_$S.pt --device cuda:1 --tag tilt > logs/probe_suff_tilt_$S.log 2>&1; P=$?
  CUDA_VISIBLE_DEVICES=1 pixi run python scripts/probe_steps_og.py $R/step_$S.pt --steps 0 100 > logs/probe_steps_tilt_$S.log 2>&1
  echo "[$(date '+%F %T')] probed $S: exit $P / $?"
done
wait $TP
