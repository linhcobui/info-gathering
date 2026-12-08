#!/usr/bin/env bash
# P_z->future+reward on the all-red cube-drawer (user 2026-11-24: no reward array here, the name is kept), 3060 Ti with a
# small batch (user: "fit it on smaller GPU, lower batch size"). Stage 1 SMT at frameskip 5 (window 377), the shell-game /
# OGBar recipe except batch 32 and coef_reward 0 -> frozen z cached per k5 step -> expanded to raw frames -> WM from
# scratch with P_ctx's cube-drawer recipe (dcv3red_sd3fm_h8f16_s0: 200k x 128) + AdaLN memory -> recall evals
# (held-out 4500-4999, seen 0-249 / 250-499), as scripts/axes_evals.sh / axes_evals_seen2.sh.
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
SMT=dcv3red_k5_smt_unif0p1_s0; WM=dcv3red_sd3fm_preward_s0; K5=data/cache/drawercube_v3red_k5_sd3_64px.zarr
RAW=data/cache/drawercube_v3red_train_sd3_64px.zarr; DEV=cuda:1
until grep -q "^\[.*\] done" logs/og_pbinfomog_seen_evals.log; do sleep 60; done
say "SMT $SMT"
pixi run python scripts/train_smt_sd3.py --cache $K5 --run-name $SMT --holdout-last 500 --coef-reward 0 --coef-unif 0.1 \
  --coef-post 1 --steps 20000 --batch-size 32 --checkpoint-activations --vram-limit-gb 7.5 --device $DEV \
  > logs/$SMT.log 2>&1 || { say "SMT failed"; exit 1; }
say "z cache"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --cache $K5 --device $DEV --overwrite \
  > logs/cache_$SMT.log 2>&1 || { say "z cache failed"; exit 1; }
pixi run python scripts/expand_k5_memory.py --k5 $K5 --raw $RAW --key smt_z/$SMT > logs/expand_$SMT.log 2>&1 \
  || { say "expand failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache $RAW --memory-key smt_z/$SMT --run-name $WM --holdout-last 500 \
  --n-history 8 --horizon 16 --batch-size 128 --grad-accum 2 --steps 200000 --validate-every 4000 --device $DEV \
  --vram-limit-gb 7.5 > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$WM --device $DEV \
  > logs/axes_dc_$WM.log 2>&1; say "dc held-out exit $?"
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$WM --device $DEV --first 0 --last 249 \
  --out figures/drawercube_recall/seen > logs/axes_dc_seen_$WM.log 2>&1; say "dc seen exit $?"
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$WM --device $DEV --first 250 --last 499 \
  --out figures/drawercube_recall/seen_b > logs/axes_dc_seen_b_$WM.log 2>&1; say "dc seen_b exit $?"
say done
