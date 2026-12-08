#!/usr/bin/env bash
# Launch the alpha = 0 control arm on the 4090 once it has room (another user's 19.5 GB job, PID 1461570, holds it),
# with its own probe watcher.
cd "$(dirname "$0")/.."
while ps -p 1461570 > /dev/null; do sleep 120; done   # kill -0 fails on another user's PID
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
echo "[$(date '+%F %T')] PID 1461570 gone; 4090 free ${free} MiB"
if [ "$free" -gt 4000 ]; then
  scripts/dc_suff_chain.sh 0 cuda:0 3.2 > logs/dc_suff_chain_w0.log 2>&1 &
  sleep 180                                            # the run dir must exist before the watcher looks
  ARM=0 exec scripts/dc_suff_probe_watch.sh > logs/dc_suff_probe_watch_w0.log 2>&1
fi
echo "not enough memory; w0 not launched"
