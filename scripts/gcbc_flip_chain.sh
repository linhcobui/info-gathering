#!/bin/bash
# CoM-flip test (user 2026-12-05): same 200 test bars (seeds 3e6 + 0..199), same 1500-step budget, final EMA policies of
# every GCBC v2 arm x 2 seeds; the two hidden end masses are swapped (c -> -c) 15 frames after the first lift's put-down
# (gcbc_v2.py rollout --flip). Priv is given the new c. Shared GPUs: a job starts on a GPU only when it has > 4.5 GB free.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
jobs_=()
for arm in dmt keyframes none priv imprint; do for s in 0 1; do for sh in 0 100; do jobs_+=("v2_${arm}_s$s $sh"); done; done; done
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
for j in "${jobs_[@]}"; do
  set -- $j; n=$1; sh=$2
  if [ -f outputs/gcbc/$n/rollout_flip_s$sh.jsonl ] && [ $(wc -l < outputs/gcbc/$n/rollout_flip_s$sh.jsonl) -ge 100 ]; then continue; fi
  while :; do
    for g in 0 1; do
      if [ $(free_mb $g) -gt 4500 ]; then gpu=$g; break 2; fi
    done
    sleep 60
  done
  MUJOCO_EGL_DEVICE_ID=$gpu nohup pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 100 --videos 3 \
    --flip --tag flip --device cuda:$gpu > logs/$n.flip_s$sh.log 2>&1 &
  log "started $n shard $sh on cuda:$gpu"
  sleep 150                                     # let it allocate before measuring free memory again
done
wait
log "done"
