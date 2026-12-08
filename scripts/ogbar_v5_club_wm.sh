#!/usr/bin/env bash
# OGBar v5: SD3-FM WM on the CLUB lam=1 carried b (user go 2026-12-03: "retrain and give me the error amount").
# Same recipe as ogv5_sd3fm_pa4rrinfomix_s0 (200k x 128, frozen b via AdaLN), then the recall evals (seen 0-249,
# seen_b 250-499, held-out) with the v5 tilt reader. CSVs -> figures/ogbar_recall_v5/{,seen,seen_b}.
set -uo pipefail
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
RAW=data/cache/ogbar_v5_train_sd3_64px.zarr; READER=figures/ogbar_tilt_reader_v5/tilt_reader.pt; OUT=figures/ogbar_recall_v5
UPD=ogpost5_xtpool4_club1_b8_s0; WM=ogv5_sd3fm_pclub1_s0; DEV=cuda:0
say() { echo "[$(date '+%F %T')] $*"; }
say "WM $WM"
pixi run python scripts/train_sd3fm.py --cache $RAW --memory-key smt_z/$UPD --run-name $WM --holdout-last 500 \
  --batch-size 128 --steps 200000 --validate-every 4000 --device $DEV --vram-limit-gb 8 > logs/$WM.log 2>&1 \
  || { say "WM failed"; exit 1; }
for SPLIT in "seen --first 0 --last 249" "seen_b --first 250 --last 499" "held-out"; do
  set -- $SPLIT; NAME=$1; shift
  DIR=$OUT; [ "$NAME" != "held-out" ] && DIR=$OUT/$NAME
  pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$WM --reader $READER --device $DEV --batch 8 "$@" \
    --out $DIR > logs/axes_og5_${NAME}_$WM.log 2>&1; say "$NAME eval exit $?"
done
say "done"
