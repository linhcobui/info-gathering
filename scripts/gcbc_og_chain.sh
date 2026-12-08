#!/bin/bash
# GCBC demo chain (2026-12-04): wait for each policy to finish 40k steps, then 50 closed-loop rollouts on new bars.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
done_train() { pixi run python -c "import torch,sys; c=torch.load('outputs/gcbc/$1/policy.pt',map_location='cpu',weights_only=False); sys.exit(0 if c['step']>=40000 else 1)" 2>/dev/null; }
for spec in "gcbc_nob cuda:0" "gcbc_b cuda:1"; do
  set -- $spec
  until [ -f outputs/gcbc/$1/policy.pt ] && done_train $1; do sleep 120; done
  echo "[$(date '+%F %T')] rollout $1"
  rm -f outputs/gcbc/$1/rollout.jsonl
  pixi run python scripts/gcbc_og.py rollout --name $1 --episodes 50 --videos 6 --device $2 2>&1 | grep -v -i warn
done
echo "[$(date '+%F %T')] chain done"
