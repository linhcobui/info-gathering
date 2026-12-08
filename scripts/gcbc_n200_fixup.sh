#!/bin/bash
# Companion to gcbc_n200_chain.sh: the GPUs are shared (VLM server + trainings), so rollout shards can die with CUDA OOM.
# Every 60 s: for every trained v2n200 run, (re)launch any shard with < 50 bars that is not running, on a GPU with
# >= 3 GB free (rollout resumes: finished bars are skipped). Ends when all runs have 200 bars; then the report.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
RUNS="v2n200_kl11gru_s0 v2n200_kl11gru_s1 v2n200_vlmkf_s0 v2n200_vlmkf_s1 v2n200_none_s1 v2n200_priv_s0"   # user 2026-12-07: one seed for no memory / true CoM
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
running() { ps -eo comm,args | awk -v n="$1" -v s="$2" '$1 ~ /python/ && /gcbc_v2.py rollout/ && index($0, "--name " n " --shard " s " ") {c++} END {print c+0}'; }
while true; do
  left=0
  for n in $RUNS; do
    for sh in 0 50 100 150; do
      f=outputs/gcbc/$n/rollout_test_s$sh.jsonl; k=$( [ -f $f ] && grep -o '"bar": [0-9]*' $f | sort -u | wc -l || echo 0 )   # unique bars
      [ $k -ge 50 ] && continue
      left=1
      grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null || continue
      [ $(running $n $sh) -gt 0 ] && continue
      for g in 1 0; do
        if [ $(free_mb $g) -ge 3000 ]; then
          log "launch $n shard $sh on GPU $g ($k/50 done)"
          MUJOCO_EGL_DEVICE_ID=$g nohup pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 50 \
            --videos 2 --device cuda:$g >> logs/$n.test_s$sh.log 2>&1 &
          sleep 40; break
        fi
      done
    done
  done
  [ $left -eq 0 ] && break
  sleep 60
done
log "all rollouts complete"
GCBC_PREFIX=v2n200 pixi run python scripts/gcbc_v2_report.py > logs/gcbc_v2n200_report.log 2>&1 && log "report written"
