#!/bin/bash
# Re-run the 100 test bars (seeded, 1000 steps) with grip-point logging per lift, for the re-grip analysis (user).
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
pids=()
for spec in "gcbc_b_ins policy_08000.pt b" "gcbc_b_ins policy_08000.pt frozen --freeze-b" "gcbc_nob_ins policy_08000.pt nob8k" "gcbc_nob_ins policy_10000.pt nob10k"; do
  set -- $spec
  for sh in 0 50; do
    pixi run python scripts/gcbc_og.py rollout --name $1 --ckpt $2 --start slot --goal-from insert --tag regrip_$3_s$sh \
       --seed-base $((2000000 + sh)) --episodes 50 --max-steps 1000 --videos 0 --device cuda:1 ${@:4} 2>&1 | grep seat_rate | sed "s/^/$3 $sh /" &
    pids+=($!); sleep 3
  done
done
wait "${pids[@]}"; echo "[$(date '+%F %T')] done"
