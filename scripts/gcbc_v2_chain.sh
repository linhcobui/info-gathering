#!/bin/bash
# GCBC v2 (docs/GCBC_MEMORY_PLAN.md, user go 2026-12-04): 4 arms x 2 training seeds on the info-gathering expert data,
# then closed-loop tests on 200 fresh bars (env seeds 3e6 + 0..199, same bars for every run), final EMA checkpoints only.
#   cuda:0 (4090):    imprint s0, imprint s1, dmt s0, none s0, priv s0
#   cuda:1 (3060 Ti): dmt s1, none s1, priv s1
# Each run: train (40k steps) -> rollouts (2 shards x 100 bars, 1500 steps). Then b-frozen controls for the b arms,
# the offline/online b check, and the report (scripts/gcbc_v2_report.py).
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
until pixi run python -c "import zarr,sys; sys.exit(0 if zarr.open_group('data/cache/ogbar_v5_search_sd3_64px.zarr','r').attrs.get('complete') else 1)" 2>/dev/null; do sleep 30; done
log "cache complete"
run() {  # mem seed device
  local n=v2_$1_s$2 gpu=${3#cuda:}
  if [ ! -f outputs/gcbc/$n/policy.pt ] || ! grep -q '"step": 40000' outputs/gcbc/$n/train.jsonl 2>/dev/null; then
    pixi run python scripts/gcbc_v2.py train --mem $1 --seed $2 --device $3 > logs/$n.train.log 2>&1 || { log "$n TRAIN FAILED"; return; }
  fi
  log "$n trained"
  for sh in 0 100; do
    MUJOCO_EGL_DEVICE_ID=$gpu pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 100 --videos 5 \
      --device $3 > logs/$n.test_s$sh.log 2>&1 &
  done
  wait; log "$n tested"
}
( run imprint 0 cuda:0 ) & sleep 20
( run imprint 1 cuda:0 ) & sleep 20
( run dmt 0 cuda:0 ) & sleep 20
( run none 0 cuda:0 ) & sleep 20
( run priv 0 cuda:0 ) & sleep 20
( run dmt 1 cuda:1 ) & sleep 20
( run none 1 cuda:1 ) & sleep 20
( run priv 1 cuda:1 ) &
wait
log "all arms trained + tested"
# controls: the same b-arm weights with b frozen at t = 0 (no evidence), 200 bars
for n in v2_imprint_s0 v2_imprint_s1 v2_dmt_s0 v2_dmt_s1; do
  for sh in 0 100; do
    g=$([ "$n" = v2_imprint_s0 ] || [ "$n" = v2_dmt_s0 ] && echo 0 || echo 1)
    MUJOCO_EGL_DEVICE_ID=$g pixi run python scripts/gcbc_v2.py rollout --name $n --shard $sh --episodes 100 --videos 0 \
      --freeze-b --tag frozen --device cuda:$g > logs/$n.frozen_s$sh.log 2>&1 &
  done
done
MUJOCO_EGL_DEVICE_ID=0 pixi run python scripts/gcbc_v2.py check_b --name v2_imprint_s0 --device cuda:0 > logs/v2_check_b_imprint.log 2>&1
MUJOCO_EGL_DEVICE_ID=0 pixi run python scripts/gcbc_v2.py check_b --name v2_dmt_s0 --device cuda:0 > logs/v2_check_b_dmt.log 2>&1
wait
log "controls done"
pixi run python scripts/gcbc_v2_report.py 2>&1 | grep -vi warn
log "done"
