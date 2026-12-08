#!/usr/bin/env bash
# 2026-11-13 (user go): P_key-frames = P_txt + FrameEnc(SD3 latent at each event's write frame) added to its token.
# Same event lists (cos_500_100k, min run 2 + gap 40), same encoder / AdaLN / WM / 200k x 128 / RoPE / 8 GB cap as
# dcv3red_sd3fm_ptxt_s0. Then the recall eval (main + positive control).
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] $*"; }
EV=outputs/event_memory/g1_v3red/student/cos_500_100k/events_all_k2_G40.npz
RUN=dcv3red_sd3fm_pkeyframes_s0
say "launching $RUN"
pixi run python scripts/train_sd3fm.py --cache data/cache/drawercube_v3red_train_sd3_64px.zarr --holdout-last 500 \
  --events $EV --key-frames --batch-size 128 --steps 200000 --validate-every 4000 --device cuda:0 --vram-limit-gb 8 \
  --compile --run-name $RUN > logs/$RUN.log 2>&1
say "training exited with $?"
[ -f logdir/sd3fm/$RUN/final_ema.pt ] || { say "no final_ema.pt"; exit 1; }
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$RUN > logs/recall_pkeyframes.log 2>&1; say "eval exit $?"
pixi run python scripts/drawercube_recall_eval.py --tag v3red --run logdir/sd3fm/$RUN --control 16 > logs/recall_pkeyframes_control.log 2>&1; say "control exit $?"
say "done"
