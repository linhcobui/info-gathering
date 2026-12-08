#!/bin/bash
# GCBC insert fine-tune chain (user 2026-12-04): insert demos -> SD3 cache -> carried b -> fine-tune gcbc_b (4090) and
# gcbc_nob (3060 Ti) on post-lift windows -> closed-loop eval of the b checkpoints first, then no-b.
cd "$(dirname "$0")/.."
export OGBAR_VER=v5 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
log() { echo "[$(date '+%F %T')] $*"; }
P="pixi run python"
until grep -q "^done:" logs/gen_ogbar_insert.log; do sleep 30; done; log "$(tail -1 logs/gen_ogbar_insert.log)"
$P -c "import zarr; zarr.open_group('data/ogbar_v5_insert.zarr','a').attrs['complete']=True"
$P scripts/cache_sd3_latents.py --zarr data/ogbar_v5_insert.zarr --device cuda:0 2>&1 | grep -vi warn | tail -2
$P scripts/gcbc_og.py cache_b --name _cacheb --device cuda:0 2>&1 | grep -vi warn | tail -1; rm -rf outputs/gcbc/_cacheb
FT="--steps 10000 --batch 256 --lr 1e-4 --ema 0.999 --ckpt-every 500"
$P scripts/gcbc_og.py finetune --name gcbc_b_ins --init gcbc_b $FT --device cuda:0 > logs/gcbc_b_ins.log 2>&1 & PB=$!
$P scripts/gcbc_og.py finetune --name gcbc_nob_ins --init gcbc_nob $FT --device cuda:1 > logs/gcbc_nob_ins.log 2>&1 & PN=$!
log "fine-tunes launched"
ev() {  # name ckpt device
  $P scripts/gcbc_og.py rollout --name $1 --ckpt $2 --start slot --goal-from insert --tag slot2k_${2%.pt} \
     --episodes 30 --max-steps 2000 --videos 4 --device $3 2>&1 | grep seat_rate | sed "s/^/$2 /"
}
wait $PB; log "b fine-tune done"
for pair in "01000 02000" "04000 06000" "08000 10000"; do
  pids=(); for c in $pair; do ev gcbc_b_ins policy_$c.pt cuda:0 & pids+=($!); sleep 5; done; wait "${pids[@]}"
done
log "b evals done"; wait $PN; log "no-b fine-tune done"
for c in 02000 06000 10000; do ev gcbc_nob_ins policy_$c.pt cuda:1 & done; wait
log "chain done"
