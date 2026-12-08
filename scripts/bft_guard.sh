#!/usr/bin/env bash
# Guard for a stage-1.5 run (docs/CARRIED_B.md): after every new latest.pt, read the ball out of the teacher's b on
# eval v2 (scripts/b_probe_eval_v2.py, on PROBE_DEV); if 0-4 swaps < THRESH from step 8k on, kill the run.
# Usage: scripts/bft_guard.sh RUN_NAME PROBE_DEV THRESH
cd "$(dirname "$0")/.."
RUN=$1; DEV=${2:-cuda:1}; TH=${3:-0.6}
CK=logdir/sd3fm/$RUN/latest.pt; last=""
while pgrep -f "run-name $RUN" > /dev/null; do
  if [ -f $CK ]; then
    m=$(stat -c %Y $CK)
    if [ "$m" != "$last" ]; then
      last=$m; sleep 60
      step=$(tail -1 logdir/sd3fm/$RUN/validation.jsonl | python3 -c "import sys,json;print(json.loads(sys.stdin.read())['step'])")
      pixi run python scripts/cache_ft_b_targets.py --run logdir/sd3fm/$RUN --checkpoint latest.pt \
        --cache data/cache/shellgame_eval_v2_sd3_64px.zarr --device $DEV --episodes-per-batch 16 > /dev/null 2>&1
      r=$(pixi run python scripts/b_probe_eval_v2.py --key smt_z/${RUN}_bstar --delete 2>/dev/null | tail -1)
      echo "[$(date '+%F %T')] step $step probe $r"
      bad=$(python3 -c "import json;r=json.loads('$r');print(int($step >= 8000 and r['0-4'] < $TH))")
      if [ "$bad" = "1" ]; then echo "GUARD STOP: ball read-out below $TH"; pkill -f "run-name $RUN"; pkill -f "bftu_sg04s_chain.sh"; exit 0; fi
    fi
  fi
  sleep 30
done
echo "guard: run ended"
