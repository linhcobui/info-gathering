#!/usr/bin/env bash
# OGBar v5 (two-tone bar) retrain (user go 2026-12-02: "train P_ctx n smt + carried b"). Same recipes as v4, v5 data:
#   lane B (cuda:1, 3060 Ti): tilt reader refit on v5 decoded frames -> P_ctx (ogv4_sd3fm_h8f16_s0 recipe: 0-4499,
#                             200k x 128, n_history 8, horizon 16) -> recall evals (seen 0-249 / 250-499, held-out)
#   lane A (cuda:0, 4090):    SMT A4 (ogv4k5_smt_reward_unif0_fpd128l2k8_s0 recipe, 40k) -> probes -> z cache ->
#                             bottleneck + min I mix (a4rr: --abs-floor bce=1e-3) -> DMT 30k -> carried b cache ->
#                             WM (ogv4_sd3fm_pa4rrinfomix_s0 recipe, 200k x 128, frozen b via AdaLN) -> recall evals
# Every v4-path script picks the store / caches from OGBAR_VER. Recall CSVs -> figures/ogbar_recall_v5/{,seen,seen_b}.
set -uo pipefail
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
K5=data/cache/ogbar_v5_k5_sd3_64px.zarr; RAW=data/cache/ogbar_v5_train_sd3_64px.zarr
READER=figures/ogbar_tilt_reader_v5/tilt_reader.pt; OUT=figures/ogbar_recall_v5
SMT=ogv5k5_smt_reward_unif0_fpd128l2k8_s0; BN=og5_a4rr_b8_infomix; UPD=ogpost5_a4rr_infomix_b8_s0
WM=ogv5_sd3fm_pa4rrinfomix_s0; PCTX=ogv5_sd3fm_h8f16_s0
mkdir -p logs $OUT/seen $OUT/seen_b
say() { echo "[$(date '+%F %T')] $*"; }

evals() {   # run device
  local R=$1 DEV=$2
  until [ -f $READER ]; do sleep 60; done
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$R --reader $READER --device $DEV --batch 8 \
    --first 0 --last 249 --out $OUT/seen > logs/axes_og5_seen_$R.log 2>&1; say "$R seen eval exit $?"
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$R --reader $READER --device $DEV --batch 8 \
    --first 250 --last 499 --out $OUT/seen_b > logs/axes_og5_seen_b_$R.log 2>&1; say "$R seen_b eval exit $?"
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$R --reader $READER --device $DEV --batch 8 \
    --out $OUT > logs/axes_og5_$R.log 2>&1; say "$R held-out eval exit $?"
}

lane_b() {
  say "B: tilt reader v5"
  pixi run python scripts/ogbar_tilt_reader.py --device cuda:1 --out figures/ogbar_tilt_reader_v5 \
    > logs/ogbar_tilt_reader_v5.log 2>&1 || { say "B: reader failed"; return 1; }
  say "B: reader $(cat figures/ogbar_tilt_reader_v5/tilt_reader.json 2>/dev/null | head -c 300)"
  say "B: P_ctx $PCTX"
  pixi run python scripts/train_sd3fm.py --cache $RAW --run-name $PCTX --holdout-last 500 --n-history 8 --horizon 16 \
    --batch-size 128 --steps 200000 --validate-every 4000 --device cuda:1 --vram-limit-gb 7.5 \
    > logs/$PCTX.log 2>&1 || { say "B: P_ctx failed"; return 1; }
  evals $PCTX cuda:1
  say "B: done"
}

lane_a() {
  local D=logdir/smt_sd3/$SMT
  say "A: SMT $SMT"
  pixi run python scripts/train_smt_sd3.py --cache $K5 --run-name $SMT --holdout-last 500 --coef-reward 1 --coef-unif 0 \
    --coef-post 1 --dec-frame framepool --dec-d 128 --dec-mem 8 --dec-chunk 8 --decoder-depth 2 --steps 40000 \
    --batch-size 128 --grad-accum 4 --checkpoint-activations --vram-limit-gb 12 --device cuda:0 \
    > logs/$SMT.log 2>&1 || { say "A: SMT failed"; return 1; }
  pixi run python scripts/probe_steps_og.py $D/final.pt --cache $K5 --steps 0 100 > logs/probe_steps_$SMT.log 2>&1
  say "A: SMT probe $(grep -o 'model step.*' logs/probe_steps_$SMT.log | tr '\n' ' ')"
  pixi run python scripts/smt_memory_gain_og.py $D/final.pt --device cuda:0 --anchors 256 > logs/memgain_$SMT.log 2>&1
  say "A: caching z"
  pixi run python scripts/cache_smt_memory.py --run $D --cache $K5 --device cuda:0 --overwrite > logs/cache_$SMT.log 2>&1 \
    || { say "A: z cache failed"; return 1; }
  say "A: bottleneck + min I (mix), reward watch floored at 1e-3"
  pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --penalty mix --train-episodes 0:4500 \
    --monitor-episodes 0:4500 --abs-floor bce=1e-3 --device cuda:0 > logs/com_bottleneck_$BN.log 2>&1 \
    || { say "A: bottleneck failed"; return 1; }
  say "A: ramp $(grep -E '"stage": ("stop"|"final")' logs/com_bottleneck_$BN.log | tr '\n' ' ' | head -c 400)"
  pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
    --train-episodes 0:4500 --steps 30000 --device cuda:0 > logs/$UPD.log 2>&1 || { say "A: DMT failed"; return 1; }
  say "A: DMT $(grep '"step": 30000' logs/$UPD.log)"
  pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
    --train-episodes 0:4500 --device cuda:0 > logs/cache_$UPD.log 2>&1 || { say "A: b cache failed"; return 1; }
  say "A: WM $WM"
  pixi run python scripts/train_sd3fm.py --cache $RAW --memory-key smt_z/$UPD --run-name $WM --holdout-last 500 \
    --batch-size 128 --steps 200000 --validate-every 4000 --device cuda:0 --vram-limit-gb 8 \
    > logs/$WM.log 2>&1 || { say "A: WM failed"; return 1; }
  evals $WM cuda:0
  say "A: done"
}

lane_b &
lane_a &
wait
say "all done"
