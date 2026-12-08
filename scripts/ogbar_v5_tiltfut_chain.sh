#!/usr/bin/env bash
# User 2026-12-04 ("finetune the 512 latent to see if it encodes COM more, then the carried b"): after the tilt_fut8
# fine-tune of the v5 SMT teacher (scripts/ogbar_v5_tiltfut_ft.sh) finishes: z probes (base vs new, training 0-399 and
# held-out 4500-4999) + memory gain -> cache z -> bottleneck (mix min I, as og5_a4rr_b8_infomix, reward read-out =
# tilt_fut8 mse, coef 1; user 2026-12-04: the frozen decoder also gets x_ctx = full latents of x_{t-1}, x_t
# (--xt-cond full --xt-ctx 2, = the WM's 8-raw-frame context) and CLUB penalises I(b_t; x_ctx), weight 1) -> DMT -> cache b -> SD3-FM WM 200k x 128 -> recall evals (seen, seen_b, held-out; first probe).
set -uo pipefail
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
K5=data/cache/ogbar_v5_k5_sd3_64px.zarr; RAW=data/cache/ogbar_v5_train_sd3_64px.zarr
READER=figures/ogbar_tilt_reader_v5/tilt_reader.pt; OUT=figures/ogbar_recall_v5
BASE=ogv5k5_smt_reward_unif0_fpd128l2k8_s0; SMT=ogv5k5_smt_tiltfut8_ft_s0
BN=og5_tiltfut8_b8_xtctx2_club1_mix; UPD=ogpost5_tiltfut8_xtctx2_club1_b8_s0; WM=ogv5_sd3fm_ptiltfut_xclub_s0; DEV=cuda:0
say() { echo "[$(date '+%F %T')] $*"; }
until [ -f logdir/smt_sd3/$SMT/final.pt ]; do sleep 60; done
pgrep -f "run-name $SMT" > /dev/null && sleep 120
say "fine-tune done: $(tail -1 logdir/smt_sd3/$SMT/validation.jsonl | tr ',' '\n' | grep -E 'val/(decoder|reward|memory_gain|reward_r2|reward_memory_gain)"' | tr -d '\n ')"
for R in $BASE $SMT; do for E in 0:400 4500:5000; do
  pixi run python scripts/probe_steps_og.py logdir/smt_sd3/$R/final.pt --cache $K5 --steps 0 50 100 150 --episodes $E \
    > logs/probe_steps_${R}_${E/:/-}.log 2>&1
  say "probe $R eps $E: $(grep -o 'model step.*' logs/probe_steps_${R}_${E/:/-}.log | tr '\n' ' ')"
done; done
say "caching z"
pixi run python scripts/cache_smt_memory.py --run logdir/smt_sd3/$SMT --cache $K5 --device $DEV --overwrite > logs/cache_$SMT.log 2>&1 \
  || { say "z cache failed"; exit 1; }
say "bottleneck $BN"
pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --penalty mix --train-episodes 0:4500 --monitor-episodes 0:4500 \
  --reward-key tilt_fut8 --reward-loss mse --coef-reward 1 --xt-cond full --xt-ctx 2 --club-lam 1 \
  --device $DEV > logs/com_bottleneck_$BN.log 2>&1 || { say "bottleneck failed"; exit 1; }
say "ramp $(grep -E '"stage": ("stop"|"final")' logs/com_bottleneck_$BN.log | tr '\n' ' ' | head -c 500)"
pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:4500 --steps 30000 --device $DEV > logs/$UPD.log 2>&1 || { say "DMT failed"; exit 1; }
say "DMT $(grep '"step": 30000' logs/$UPD.log)"
pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:4500 --device $DEV > logs/cache_$UPD.log 2>&1 || { say "b cache failed"; exit 1; }
say "carried b metrics: $(grep -o '"carried_b_c_view_r2[a-z_0-9]*": [-0-9.]*' outputs/com_post/$UPD/metrics.json | tr '\n' ' ')"
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache $RAW --memory-key smt_z/$UPD --run-name $WM --holdout-last 500 \
  --batch-size 128 --steps 200000 --validate-every 4000 --device $DEV --vram-limit-gb 8 > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
for SPLIT in "seen --first 0 --last 249" "seen_b --first 250 --last 499" "held-out" "seen --first 0 --last 499 --probes first" "held-out --probes first"; do
  set -- $SPLIT; NAME=$1; shift
  DIR=$OUT; [ "$NAME" != "held-out" ] && DIR=$OUT/$NAME
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --reader $READER --device $DEV --batch 8 "$@" \
    --out $DIR > logs/axes_og5_${NAME}_$WM.log 2>&1; say "$NAME $* eval exit $?"
done
say "done"
