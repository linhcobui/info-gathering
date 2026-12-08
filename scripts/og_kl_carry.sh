#!/bin/bash
# Carry KL-anneal stages of ogv5_ra_gkl_s0 (docs/KL_ANNEAL_METHOD.md step 4) on OGBar v5: raw 512-d belief centre mu_t of
# the stage -> smt_z/ogv5_gkl<XX>_mu512 in the k5 cache -> DMT updater, 30k steps (same as the 8-d b updater
# ogpost5_a4rr_infomix_b8_s0) -> metrics.json (same CoM read-out as b's). The 1 GB target is deleted after training.
# Stages: 9 (KL 4.6 nats, 8 active dims), 11 (1.4 nats, 6 dims), 12 (0.43 nats, 2-3 dims).
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
log() { echo "[$(date '+%F %T')] $*"; }
CA=data/cache/ogbar_v5_k5_sd3_64px.zarr
for XX in ${STAGES:-12 11 09}; do
  N=ogv5_gkl${XX}_mu512
  if [ ! -f outputs/com_post/ogpost5_gkl${XX}_mu512_s0/metrics.json ]; then
    [ -d $CA/smt_z/$N ] || pixi run python scripts/rate_bstar_from_ckpt.py --raw --cache $CA \
      --ckpt logdir/smt_sd3/ogv5_ra_gkl_s0/stage_$XX.pt --name $N --device cuda:0 > logs/$N.target.log 2>&1 \
      || { log "$N TARGET FAILED"; continue; }
    log "$N target written"
    pixi run python scripts/com_post_updater_og.py train --target-key smt_z/$N --name ogpost5_gkl${XX}_mu512_s0 \
      --steps 30000 --device cuda:0 > logs/ogpost5_gkl${XX}_mu512_s0.log 2>&1 || { log "$N UPDATER FAILED"; continue; }
  fi
  log "$N carried"; rm -rf $CA/smt_z/$N
done
log "done"
