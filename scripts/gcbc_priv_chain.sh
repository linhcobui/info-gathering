#!/bin/bash
# Privileged-CoM ceiling (user 2026-12-04): the same pipeline as gcbc_b / gcbc_b_ins with b := the true CoM offset.
# base 40k -> insert fine-tune 10k (same post-lift windows) -> the same 100 test bars (2000 steps) at 8k and 10k.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
log() { echo "[$(date '+%F %T')] $*"; }
P="pixi run python"
$P scripts/gcbc_og.py train --name gcbc_priv --priv-com --device cuda:0 2>&1 | grep -vi warn | grep -E "step\": (1|10000|20000|30000|40000)," ; log "base done"
$P scripts/gcbc_og.py finetune --name gcbc_priv_ins --init gcbc_priv --steps 10000 --batch 256 --lr 1e-4 --ema 0.999 --ckpt-every 500 --device cuda:0 2>&1 | grep -vi warn | tail -1; log "fine-tune done"
pids=()
for c in 08000 10000; do for sh in 0 50; do
  t=test${c%000}k_priv_s$sh; [ $c = 08000 ] && t=test8k_priv_s$sh; [ $c = 10000 ] && t=test10k_priv_s$sh
  $P scripts/gcbc_og.py rollout --name gcbc_priv_ins --ckpt policy_$c.pt --start slot --goal-from insert --tag $t \
     --seed-base $((2000000 + sh)) --episodes 50 --max-steps 2000 --device cuda:$((sh / 50)) 2>&1 | grep seat_rate | sed "s/^/$t /" &
  pids+=($!); sleep 3
done; done
wait "${pids[@]}"; log "done"
