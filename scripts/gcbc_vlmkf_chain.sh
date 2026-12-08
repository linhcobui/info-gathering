#!/bin/bash
# Keyframe baseline of Workspace Models (arXiv 2609.20820) on the v5 insert task (user 2026-12-07, "VLM in the loop,
# follow it to a T"): scripts/keyframe_vlm.py (rule + prompt), gcbc_v2.py --mem vlmkf (frame stacking).
#   1. vLLM server (our Qwen3.5-9B, non-thinking, GPU 0; the paper used Qwen3-VL-8B) -> label the seated search demos with the online rule (regenerated
#      closed-loop, EGL on GPU 1)
#   2. stop the server; train v2_vlmkf_s0 (cuda:0) and v2_vlmkf_s1 (cuda:1) at once: same recipe as every v2 arm
#      (40k steps, same batches / noise)
#   3. server again; closed-loop rollouts, VLM in the loop: 200 bars x 2 seeds (4 shards x 50 each, GPU 1); report
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
SRV=
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
wait_gpu() {  # gpu MiB: the GPUs are shared (other users / sessions); wait until this much is free for 2 min
  local ok=0; until [ $ok -ge 4 ]; do if [ $(free_mb $1) -ge $2 ]; then ok=$((ok + 1)); else ok=0; fi; sleep 30; done
}
start_server() {
  wait_gpu 0 11500
  if [ $(free_mb 0) -ge 15000 ]; then export MEM=0.62 OFFLOAD=0; else export MEM=0.45 OFFLOAD=3; fi
  log "GPU 0 has $(free_mb 0) MiB free: starting the VLM server (MEM $MEM, CPU offload $OFFLOAD GiB)"
  setsid scripts/keyframe_vlm_server.sh >> logs/kf_vlm_server.log 2>&1 &
  SRV=$!
  until curl -sf localhost:8011/health > /dev/null; do
    kill -0 $SRV 2>/dev/null || { log "SERVER DIED (logs/kf_vlm_server.log)"; exit 1; }; sleep 5
  done; log "VLM server up"
}
stop_server() { kill -TERM -- -$SRV 2>/dev/null; while curl -sf localhost:8011/health > /dev/null; do sleep 3; done; sleep 10; log "VLM server stopped"; }

start_server
MUJOCO_EGL_DEVICE_ID=1 pixi run python scripts/keyframe_vlm.py label --workers ${WORKERS:-24} > logs/kf_vlm_label.log 2>&1 \
  || { log "LABEL FAILED"; stop_server; exit 1; }
pixi run python scripts/keyframe_vlm.py summary > logs/kf_vlm_summary.log 2>&1; log "labelled: $(cat logs/kf_vlm_summary.log)"
stop_server
for s in 0 1; do
  n=v2_vlmkf_s$s; wait_gpu $s 4000
  grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null || \
    pixi run python scripts/gcbc_v2.py train --mem vlmkf --name $n --seed $s --device cuda:$s > logs/$n.train.log 2>&1 &
done; wait
for s in 0 1; do grep -q '"step": 40000' outputs/gcbc/v2_vlmkf_s$s/train.jsonl || { log "v2_vlmkf_s$s TRAIN FAILED"; exit 1; }; done
log "trained"
start_server
wait_gpu 1 5000
for s in 0 1; do for sh in 0 50 100 150; do
  MUJOCO_EGL_DEVICE_ID=1 pixi run python scripts/gcbc_v2.py rollout --name v2_vlmkf_s$s --shard $sh --episodes 50 --videos 2 \
    --device cuda:1 > logs/v2_vlmkf_s$s.test_s$sh.log 2>&1 &
done; done; wait; log "tested"
stop_server
pixi run python scripts/gcbc_v2_report.py > logs/gcbc_v2_report.log 2>&1 && log "report written"
