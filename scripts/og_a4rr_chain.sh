#!/usr/bin/env bash
# Re-ramp of the full-data A4 carried b (user 2026-11-26: "go reramp i wanna see this. no BPTT").
# og_a4full_chain.sh's min-I ramp stopped at lambda* = lambda0 (I 4.3 -> 3.1 nats): its reward-BCE watch (floor ~1.2e-4,
# threshold 1.5e-4) tripped on noise at stage 1. Same SMT and z cache; changes:
#   bottleneck  --abs-floor bce=1e-3 (reward still essentially solved; MSE watch unchanged, 2 % / 3 sd)
#   DMT         30k steps (was 6k; carried-vs-b* MSE 0.27 train / 0.46 monitor of target variance 2.8)
#   WM          same recipe: 0-4499, 200k x 128, frozen carried b through AdaLN
#   evals       seen 0-249 / 250-499 + held-out 4500-4999, plot rec_og_a4rr
set -uo pipefail
cd "$(dirname "$0")/.."
SMT=ogv4k5_smt_reward_unif0_fpd128l2k8_s0
BN=og_a4rr_b8_infomix; UPD=ogpost_a4rr_infomix_b8_s0; WM=ogv4_sd3fm_pa4rrinfomix_s0
G=cuda:0; S=cuda:1
say() { echo "[$(date '+%F %T')] $*"; }
say "bottleneck + min I (mix), reward watch floored at 1e-3"
pixi run python scripts/com_bottleneck_og.py --smt $SMT --name $BN --penalty mix --train-episodes 0:4500 \
  --monitor-episodes 0:4500 --abs-floor bce=1e-3 --device $G > logs/com_bottleneck_$BN.log 2>&1 || { say "bottleneck failed"; exit 1; }
say "ramp: $(grep -E '"stage": ("floor"|[0-9]+|"stop"|"final")' logs/com_bottleneck_$BN.log | python3 -c '
import sys, json
for l in sys.stdin:
    r = json.loads(l); s = r["stage"]
    if s == "floor": print("floor thr", {k: round(v, 5) for k, v in r["threshold"].items()}, end="; ")
    elif s == "stop": print("lambda*", f"{r[\"lam_star\"]:.2e}", "k*", r["k_star"], end="; ")
    elif s == "final": print("final I", round(r["I_mog"], 2), "mse", round(r["mse"], 4), "bce", f"{r[\"bce\"]:.1e}", end="")
    else: print(f"k{s} I {r[\"I_mog\"]:.2f} over {r[\"over\"]}", end="; ")
')"
say "DMT 30k"
pixi run python scripts/com_post_updater_og.py train --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:4500 --steps 30000 --device $G > logs/$UPD.log 2>&1 || { say "DMT failed"; exit 1; }
say "DMT: $(grep '"step": 30000' logs/$UPD.log)"
pixi run python scripts/com_post_updater_og.py cache --smt $SMT --name $UPD --bottleneck outputs/com_bottleneck/$BN \
  --train-episodes 0:4500 --device $G > logs/cache_$UPD.log 2>&1 || { say "b cache failed"; exit 1; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache data/cache/ogbar_v4_train_sd3_64px.zarr --memory-key smt_z/$UPD \
  --run-name $WM --holdout-last 500 --batch-size 128 --steps 200000 --validate-every 4000 --device $G --vram-limit-gb 8 \
  > logs/$WM.log 2>&1 || { say "WM failed"; exit 1; }
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $G --batch 8 --first 0 --last 249 \
  --out figures/ogbar_recall/seen > logs/axes_og_seen_$WM.log 2>&1 &
P1=$!
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $S --batch 8 --first 250 --last 499 \
  --out figures/ogbar_recall/seen_b > logs/axes_og_seen_b_$WM.log 2>&1
say "seen_b eval exit $?"; wait $P1; say "seen eval exit $?"
pixi run python scripts/plot_exp1_recall.py --exp rec_og_a4rr --envs og --og-which seen > logs/plot_rec_og_a4rr.log 2>&1
say "plot exit $?"
pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --device $G --batch 8 \
  > logs/axes_og_$WM.log 2>&1; say "held-out eval exit $?"
pixi run python scripts/plot_exp1_recall.py --exp rec_og_a4rr --envs og > logs/plot_rec_og_a4rr_heldout.log 2>&1
say done
