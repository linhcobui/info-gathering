#!/usr/bin/env bash
# Probe the cube-drawer sufficiency runs (scripts/dc_suff_chain.sh) every 3000 steps:
# scripts/probe_suff_dc.py (content probes from z at hidden_end + decoder error on the opening, 2,000 training eps) and
# scripts/imagine_open_dc.py (imagined first_open frame -> slot reader, 500 training eps). On cuda:1 (the 4090 is full).
# --keep-every 2500 only fires on validation steps (every 1000), i.e. every 5000; so this snapshots latest.pt (saved
# at every validation) as snap_<S>.pt when validation.jsonl reaches step S. Arms without a run dir are skipped.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
DEV=${1:-cuda:1}   # one watcher per arm: ARM=0 scripts/dc_suff_probe_watch.sh
last() { tail -1 $1/validation.jsonl 2>/dev/null | python3 -c "import json,sys;print(json.loads(sys.stdin.read())['step'])" 2>/dev/null || echo 0; }
for S in 3000 6000 9000 12000 15000 18000 21000 24000; do
  for A in ${ARM:-30}; do
    R=logdir/smt_sd3/dcv3red_k5_smt_a4k20_w${A}_s0
    [ -d $R ] || continue
    until [ "$(last $R)" -ge $S ]; do
      pgrep -f "run-name dcv3red_k5_smt_a4k20_w${A}_s0" > /dev/null || { echo "w$A not running at $S"; continue 2; }
      sleep 30
    done
    [ "$(last $R)" -eq $S ] || { echo "w$A: missed step $S (now $(last $R))"; continue; }
    sleep 40; cp $R/latest.pt $R/snap_$S.pt
    pixi run python scripts/probe_suff_dc.py $R/snap_$S.pt --device $DEV --batch 8 --tag a4k20 > logs/probe_suff_dc_w${A}_$S.log 2>&1; P=$?
    pixi run python scripts/imagine_open_dc.py $R/snap_$S.pt --device $DEV --batch 8 --tag a4k20 > logs/imagine_open_dc_w${A}_$S.log 2>&1
    echo "[$(date '+%F %T')] w$A step $S: probe exit $P, imagine exit $?"
  done
done
