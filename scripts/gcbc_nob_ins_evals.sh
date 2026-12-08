#!/bin/bash
# No-b insert fine-tune evals (1000 steps, 30 bars, all videos): 2k and 6k now, 10k when the fine-tune finishes.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
ev() { pixi run python scripts/gcbc_og.py rollout --name gcbc_nob_ins --ckpt $1 --start slot --goal-from insert \
         --tag slot1k_${1%.pt} --episodes 30 --max-steps 1000 --videos 30 --device cuda:0 2>&1 | grep seat_rate | sed "s/^/$1 /"; }
ev policy_02000.pt & ev policy_06000.pt &
until [ -f outputs/gcbc/gcbc_nob_ins/policy_10000.pt ]; do sleep 30; done; sleep 30
ev policy_10000.pt
wait; echo "[$(date '+%F %T')] done"
