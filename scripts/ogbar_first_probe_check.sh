#!/bin/bash
# Fingerprint check (2026-12-04): score each episode's FIRST probe (no earlier tilt in the episode) on seen (0-499) and
# held-out (4500-4999) episodes. A memory that recalls the episode instead of inferring CoM from evidence is already
# good at the first probe on SEEN episodes; real inference only helps after a probe has been seen.
cd /home/linhco/info-gathering
run() {  # ver run reader out first last
  OGBAR_VER=$1 pixi run python scripts/ogbar_recall_eval.py --run logdir/sd3fm/$2 --reader $3 --out $4 --first $5 --last $6 \
    --probes first --device cuda:1 --batch 8 > logs/firstprobe_$2_$5.log 2>&1; echo "$(date +%T) $2 $5-$6 exit $?"
}
R4=figures/ogbar_tilt_reader/tilt_reader.pt; R5=figures/ogbar_tilt_reader_v5/tilt_reader.pt
for R in ogv5_sd3fm_h8f16_s0 ogv5_sd3fm_pa4rrinfomix_s0 ogv5_sd3fm_pclub1_s0; do
  run v5 $R $R5 figures/ogbar_recall_v5/seen 0 499
  [ -f figures/ogbar_recall_v5/recall_${R}_first.csv ] || run v5 $R $R5 figures/ogbar_recall_v5 4500 4999
done
for R in ogv4_sd3fm_oracle_cview_lift_s0 ogv4_sd3fm_pa4rrinfomix_s0 ogv4_sd3fm_h8f16_s0; do
  run v4 $R $R4 figures/ogbar_recall/seen 0 499
  [ -f figures/ogbar_recall/recall_${R}_first.csv ] || run v4 $R $R4 figures/ogbar_recall 4500 4999
done
echo ALL DONE
