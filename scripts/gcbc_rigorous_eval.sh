#!/bin/bash
# Rigorous b vs no-b comparison of the insert-fine-tuned GCBC policies (user 2026-12-04). Protocol: docs/GCBC_DEMO.md.
#   1. selection: every arm x checkpoint {1k,2k,3k,4k,6k,8k,10k} on selection bars (env seeds 1e6 + 0..29), 1000 steps
#      (b at 1k/2k/4k/6k ran 2000 steps before this protocol: scored as seated within 1000)
#   2. each arm's best checkpoint (seat rate within 1000 steps, ties -> earlier) is frozen
#   3. test: FRESH bars (env seeds 2e6 + 0..99), same bars for every condition, torch seeded per bar:
#        b      gcbc_b_ins   best ckpt
#        frozen gcbc_b_ins   same ckpt, --freeze-b (b never updated after t = 0: same weights, no evidence)
#        nob    gcbc_nob_ins best ckpt
#      plus both arms at the pre-specified final checkpoint 10k (secondary)
#   4. scripts/gcbc_rigorous_report.py
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
log() { echo "[$(date '+%F %T')] $*"; }
ro() {  # name ckpt tag seed_base episodes device [extra]
  pixi run python scripts/gcbc_og.py rollout --name $1 --ckpt $2 --start slot --goal-from insert --tag $3 \
     --seed-base $4 --episodes $5 --max-steps ${MAXS:-1000} --device $6 ${@:7} 2>&1 | grep seat_rate | sed "s/^/$1 $3 /"
}
# --- 1. selection (missing pieces)
until [ -f outputs/gcbc/gcbc_nob_ins/policy_10000.pt ]; do sleep 30; done; sleep 20
pids=()
for c in 01000 03000 04000 08000; do
  [ -f outputs/gcbc/gcbc_nob_ins/rollout_slot1k_policy_$c.jsonl ] || { ro gcbc_nob_ins policy_$c.pt slot1k_policy_$c 1000000 30 cuda:1 & pids+=($!); sleep 3; }
done
wait "${pids[@]}"
while pgrep -f "tag slot1k_policy" > /dev/null; do sleep 20; done       # the other selection evals still running
log "selection evals done"
sel=$(pixi run python scripts/gcbc_rigorous_report.py --select 2>/dev/null | tail -1)   # "<b ckpt> <nob ckpt>"
read CB CN <<< "$sel"; log "selected: b $CB, nob $CN"
# --- 3. test on fresh bars (2 shards of 50 per condition), 2000 steps (user 2026-12-04); scored within 1000 and 2000
MAXS=2000
pids=()
for sh in 0 50; do
  sb=$((2000000 + sh))
  ro gcbc_b_ins   policy_$CB.pt test_b_s$sh      $sb 50 cuda:0 & pids+=($!); sleep 3
  ro gcbc_b_ins   policy_$CB.pt test_frozen_s$sh $sb 50 cuda:0 --freeze-b & pids+=($!); sleep 3
  ro gcbc_nob_ins policy_$CN.pt test_nob_s$sh    $sb 50 cuda:1 & pids+=($!); sleep 3
done
wait "${pids[@]}"; log "primary test done"
pids=()
for sh in 0 50; do
  sb=$((2000000 + sh))
  [ "$CB" = 10000 ] || { ro gcbc_b_ins policy_10000.pt test10k_b_s$sh $sb 50 cuda:0 & pids+=($!); sleep 3; }
  [ "$CN" = 10000 ] || { ro gcbc_nob_ins policy_10000.pt test10k_nob_s$sh $sb 50 cuda:1 & pids+=($!); sleep 3; }
done
wait "${pids[@]}"; log "secondary (10k) test done"
for ms in 1000 2000; do for sc in inserted seated; do
  pixi run python scripts/gcbc_rigorous_report.py --score $sc --max-step $ms 2>&1 | grep -vi warn; done; done
log "done"
