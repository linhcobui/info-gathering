#!/usr/bin/env bash
# P_z->future+reward + VLM triplet loss, then IMPRINT-style fine-tune with the posterior (user go 2026-11-19;
# docs/TRIPLETLOSS_TESTS.md section 6). Waits for the routed VLM pairs, builds the triplets, stage 1 (one decoder for
# future latents + reward, + triplet loss on the teacher z at each test's anchor frame), caches z + MLP probe, then
# the fine-tune (posterior, 60k x 128 windows) and the three evals.
# Usage: scripts/ptrip_sg04s_chain.sh DEVICE
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:-cuda:0}
say() { echo "[$(date '+%F %T')] $*"; }
SMT=sg04s_smt_rewardtrip_unif0p1_s0
WM=sg04s_sd3fm_prewardtrip_ft_posterior_s0
say "waiting for the routed VLM pairs"
until grep -qE "CHAIN DONE|Traceback" logs/triplet_vlm_routed.log; do sleep 60; done
grep -q "CHAIN DONE" logs/triplet_vlm_routed.log || { say "VLM chain failed"; exit 1; }
pixi run python scripts/build_triplets_sg.py --out outputs/triplet_tests/triplets.json > logs/build_triplets.log 2>&1 \
  || { say "build triplets failed"; exit 1; }
say "$(tail -1 logs/build_triplets.log)"
say "stage 1 $SMT"
pixi run python scripts/train_smt_sd3.py --cache data/cache/shellgame_train04s_sd3_64px.zarr --run-name $SMT \
  --target future --coef-unif 0.1 --coef-reward 1 --triplets outputs/triplet_tests/triplets.json --coef-trip 1 \
  --trip-margin 1 --trip-batch 32 --monitor-episodes 6700:7200 --device $DEV --vram-limit-gb 20 \
  > logs/$SMT.log 2>&1 || { say "stage 1 failed"; exit 1; }
say "cache z + probe"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --device $DEV --cache \
  data/cache/shellgame_train04s_sd3_64px.zarr data/cache/shellgame_eval_v2_sd3_64px.zarr \
  > logs/cache_$SMT.log 2>&1 || { say "cache failed"; exit 1; }
pixi run python scripts/smt_sd3_probe.py --key smt_z/$SMT --device $DEV > logs/probe_$SMT.log 2>&1; say "probe exit $?"
say "fine-tune $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/shellgame_train04s_sd3_64px.zarr \
  --smt-finetune logdir/smt_sd3/$SMT --smt-memory posterior --coef-post 1.0 --coef-unif 0.1 \
  --run-name $WM --batch-size 128 --grad-accum 4 --steps 60000 --validate-every 4000 --device $DEV \
  > logs/$WM.log 2>&1 || { say "fine-tune failed"; exit 1; }
for st in v2 lifts_seen lifts_unseen; do
  pixi run python scripts/eval_shellgame_sd3.py --run logdir/sd3fm/$WM --checkpoint final_ema.pt --store $st --max-swaps 4 \
    --device $DEV > logs/h4_${WM}_$st.log 2>&1; say "eval $st exit $?"
done
say done
