#!/bin/bash
# Kill the elapsed-time component of the memory (user 2026-12-06: "try club n probe if it works"). Fine-tune the KL-anneal
# teacher from stage 11 (stage_11_full.pt = stage-11 teacher + memory noise, rest from final.pt; the decoder was frozen for
# every KL stage, so it is the same) at the fixed stage-11 KL weight, decoder frozen, plus CLUB on I(mu_t; t)
# (--coef-club-t, q(t-bin | mu_t) categorical, 40 bins of 5 k5 steps; 500 q-only steps first). Then cache raw mu (512) and
# probe it (scripts/time_component.py: R2 of t and of c, 15-NN, held-out play eps). One weight at a time (GPU0 is shared).
# v2 (22:58): the first try collapsed the memory (active dims 5.8 -> 0.1, memory gain 0) because the adapter is not in the
# stage files: final.pt's (stage 17) adapter cannot read the stage-11 z (memory gain 0.0004 at step 0 vs 0.023 in the
# anneal), so nothing defended z. Now 1500 warm-up steps with KL weight 0 and no CLUB (adapter + q re-fit), then the
# stage-11 KL weight + CLUB; weight 0 = the same schedule without CLUB (control).
cd "$(dirname "$0")/.."
export OGBAR_VER=v5
log() { echo "[$(date '+%F %T')] $*"; }
CA=data/cache/ogbar_v5_k5_sd3_64px.zarr
gpu() {  # first GPU with >= 9 GB free (GPU0 is shared with GCBC and another session's RMBench jobs); waits
  while true; do
    g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2 >= 9000 {print $1; exit}')
    [ -n "$g" ] && { echo $g; return; }; sleep 60
  done
}
for W in ${WEIGHTS:-0.1 0}; do
  T=$(echo $W | tr . p); R=ogv5_gkl11w_clubt${T}_s0; N=ogv5_gkl11w_clubt${T}_mu512
  if [ ! -f logdir/smt_sd3/$R/final.pt ]; then
    G=$(gpu); log "$R training on cuda:$G"; rm -rf logdir/smt_sd3/$R
    pixi run python scripts/train_smt_sd3.py --cache $CA --run-name $R --holdout-last 500 --monitor-episodes 4000:4500 \
      --d-model 512 --n-heads 8 --encoder-depth 8 --decoder-depth 2 --posterior-depth 8 --checkpoint-activations \
      --target future --coef-unif 0 --coef-post 1 --coef-reward 1 --reward-loss bce --dec-chunk 8 --dec-frame framepool \
      --dec-d 128 --dec-mem 8 --memory gauss --logvar-init -4.158883 --adapter --rate kl --lam-mode stairs \
      --lam-values 0.0035235688448 --stage-start 1500 --stage-steps 100000 --n-stages 1 --dec-freeze 0:0 --init-from logdir/smt_sd3/ogv5_ra_gkl_s0/stage_11_full.pt \
      --coef-club-t $W --club-t-bins 40 --club-t-start 1500 --batch-size 128 --grad-accum 4 --steps 6000 --lr 3e-4 \
      --warmup-steps 200 --validate-every 500 --val-monitor --val-shuffle --precision bf16 --device cuda:$G --seed 0 --no-wandb \
      > logs/$R.log 2>&1 || { log "$R TRAIN FAILED"; continue; }
  fi
  log "$R trained"; sleep 31
  G=$(gpu)
  [ -d $CA/smt_z/$N ] || pixi run python scripts/rate_bstar_from_ckpt.py --raw --cache $CA \
    --ckpt logdir/smt_sd3/$R/final.pt --name $N --device cuda:$G > logs/$N.target.log 2>&1 || { log "$N TARGET FAILED"; continue; }
  pixi run python scripts/time_component.py --target "z target, stage 11 (no CLUB)=smt_z/ogv5_gkl11_mu512" \
    --target "z target, stage 11 + CLUB on t (weight $W)=smt_z/$N" --out outputs/com_post/time_component_w_clubt$T --device cuda:$G \
    > logs/time_component_clubt$T.log 2>&1 || { log "$R PROBE FAILED"; continue; }
  log "$R probed"
done
log "done"
