#!/bin/bash
# User 2026-12-07: every GCBC arm on the FIRST 200 seated expert demos only (validation = the next 100 seated demos).
# Arms: none, P_key-frames, ours (512-d z KL stage 11, GRU DMT updater), true CoM, and the Workspace Keyframe baseline
# (vlmkf, Qwen3.5-9B in the loop; its demo labels exist for these 300 demos). No 8-d b (user). Same recipe otherwise
# (40k steps, same batches / noise per seed); then 200 bars x 2 seeds (4 shards x 50) and the report
# (outputs/gcbc/v2n200_report.md). The VLM server (scripts/keyframe_vlm_server.sh) must stay up for vlmkf rollouts.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
job() {  # arm seed gpu
  local m=$1 s=$2 g=$3 n=v2n200_$1_s$2 extra=()
  case $m in
    kl11gru) extra=(--mem dmt --updater outputs/com_post/ogpost5_gkl11_gru_s_s0/updater.pt) ;;
    *) extra=(--mem $m) ;;
  esac
  grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null || \
    pixi run python scripts/gcbc_v2.py train "${extra[@]}" --n-train 200 --name $n --seed $s --device cuda:$g > logs/$n.train.log 2>&1 \
    || { log "$n TRAIN FAILED"; return; }
  log "$n trained"
  for sh in 0 50 100 150; do
    MUJOCO_EGL_DEVICE_ID=$g pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 50 --videos 2 \
      --device cuda:$g > logs/$n.test_s$sh.log 2>&1 &
  done; wait; log "$n tested"
}
# GPU 0 (4090, shares with the VLM server): 3 lanes; GPU 1 (3060 Ti): 2 lanes
( job vlmkf 0 0; job none 0 0; job priv 1 0 ) &
( job kl11gru 0 0; job priv 0 0 ) &
( job vlmkf 1 0 ) &   # P_key-frames stopped (user 2026-12-07)
( job kl11gru 1 1; job none 1 1 ) &
# ( job keyframes 1 1 ) &   # P_key-frames stopped (user 2026-12-07)
wait
GCBC_PREFIX=v2n200 pixi run python scripts/gcbc_v2_report.py > logs/gcbc_v2n200_report.log 2>&1 && log "report written"
