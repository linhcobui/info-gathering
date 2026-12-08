#!/usr/bin/env bash
# press_button, H = 48 + teacher reading the decoder's rate-limited view (docs/PRESS_BUTTON.md §5.2).
# Selection rule as pb_chain2.sh, all on the VALIDATION demos (seeds 4000-4019): lowest slot-0 policy loss over all
# frames with the own memory. R0 pick (done by hand with that rule over pb_r0h48{v,nt,sv}_s0): pb_r0h48sv_s0 ckpt_20000.
# Then: calib -> memory KL anneal (lam x1.5 / 1000 steps, 24 stages) -> stage pick -> probes -> DMT (GRU) -> final
# test set (seeds 5000-5019) + sim eval (official protocol; dmt and frozen 30 seeds each in parallel, then teacher 20). Nothing after the stage pick chooses.
#   nohup bash scripts/pb_chain3.sh > outputs/pb_mem/chain3.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
DEV=cuda:0; O=outputs/pb_mem; R0=pb_r0h48sv_s0; BEST=ckpt_20000; R=pb_klh48sv_s0
FLAGS="--horizon 48 --view-bottleneck 32 --shared-view"
VAL="--cache data/rmbench/pbtest_dino --ann data/rmbench/pbtest_annotation.json"
log() { echo "[$(date '+%F %T')] $*"; }
VB=$(pixi run python -c "import torch;print(torch.load('$O/$R0/$BEST.pt',map_location='cpu',weights_only=False)['extra']['view_beta'])" 2>/dev/null | tail -1)
log "R0 $R0 $BEST view_beta $VB"
if [ ! -f $O/$R/train.log ]; then                     # (relaunch-safe: a running anneal is waited for, not restarted)
  pixi run python scripts/pb_mem.py calib --name $R0 --init-ckpt $BEST.pt --device $DEV > $O/$R0/calib_$BEST.log 2>&1 \
    || { log "calib FAILED"; exit 1; }
  log "calib $(tail -1 $O/$R0/calib_$BEST.log)"
  mkdir -p $O/$R
  pixi run python scripts/pb_mem.py train --name $R --init-from $R0 --init-ckpt $BEST.pt --anneal $FLAGS \
    --view-fixed $VB --lam-factor 1.5 --stage-steps 1000 --n-stages 24 --device $DEV > $O/$R/train.log 2>&1 \
    || { log "anneal FAILED"; exit 1; }
fi
until grep -q "^done" $O/$R/train.log; do grep -q Traceback $O/$R/train.log && { log "anneal FAILED"; exit 1; }; sleep 30; done
log "anneal done"
for f in $O/$R/stage_*.pt; do
  pixi run python scripts/pb_diag.py --ckpt $f $VAL --tag val --device $DEV > /dev/null 2>&1
done
ST=$(python3 - <<'EOF'
import json, glob, re
rows = []
for f in glob.glob("outputs/pb_mem/pb_klh48sv_s0/stage_*.diag_val.json"):
    d = json.load(open(f)); s = re.findall(r"stage_(\w+)\.diag", f)[0]
    rows.append((d["own"]["all"], s, d))
rows.sort()
json.dump([dict(stage=s, **d) for _, s, d in rows], open("outputs/pb_mem/pb_klh48sv_s0/select_stage.json", "w"), indent=1)
print(rows[0][1])
EOF
)
log "stage pick $ST"
STAGES=$(ls $O/$R/stage_*.pt | sed 's/.*stage_\(.*\)\.pt/\1/' | tr '\n' ' ')
pixi run python scripts/pb_probe.py --run $R --stages $STAGES --device $DEV > $O/$R/probe_val.log 2>&1 || log "probe FAILED"
pixi run python scripts/pb_dmt.py --run $R --stage $ST --device $DEV > $O/$R/dmt_$ST.log 2>&1 || { log "DMT FAILED"; exit 1; }
pixi run python scripts/pb_probe.py --run $R --dmt $ST --device $DEV > $O/$R/probe_dmt_$ST.log 2>&1 || log "probe dmt FAILED"
log "DMT $ST done"
# sim phase: final-test collectors (seeds already saved; they resume from seed.txt) + the eval
cd submodules/rmbench
for s in 5000 5010; do
  CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore::UserWarning nohup pixi run -e rmbench python ../../scripts/rmbench_collect.py \
    --task press_button --n 10 --seed-start $s --save ./data/pbF_s$s > ../../data/rmbench/pbF_s${s}_collect.log 2>&1 &
done
cd ../..
log "collectors started"
(
  sleep 600
  until [ $(ls submodules/rmbench/data/pbF_s50*/_tmp_collect_*/press_button/aloha_agilex/data/episode_*.hdf5 2>/dev/null | wc -l) -ge 20 ] \
        && ! pgrep -f "rmbench_collect.py --task press_button" > /dev/null; do sleep 60; done
  python3 scripts/pb_testset.py --glob 'pbF_s5*' --name pbfinal
  pixi run -e rmbench python scripts/cache_dino_rmbench.py --manifest data/rmbench/pbfinal_manifest.json \
    --out data/rmbench/pbfinal_dino --device $DEV > data/rmbench/pbfinal_dino.log 2>&1
  FIN="--cache data/rmbench/pbfinal_dino --ann data/rmbench/pbfinal_annotation.json"
  pixi run python scripts/pb_diag.py --ckpt $O/$R/stage_$ST.pt $FIN --tag final --device $DEV > /dev/null 2>&1
  pixi run python scripts/pb_probe.py --run $R --stages $ST --test-cache data/rmbench/pbfinal_dino \
    --test-ann data/rmbench/pbfinal_annotation.json --tag _final --device $DEV > $O/$R/probe_final.log 2>&1
  pixi run python scripts/pb_probe.py --run $R --dmt $ST --test-cache data/rmbench/pbfinal_dino \
    --test-ann data/rmbench/pbfinal_annotation.json --tag _final --device $DEV > $O/$R/probe_dmt_final.log 2>&1
  log "final test scored"
) &
cd submodules/rmbench
ev() {  # arm n
  CUDA_VISIBLE_DEVICES=0 pixi run -e rmbench python ../../scripts/pb_eval.py --run $R --stage $ST --arm $1 --n $2 \
    --out ../../$O/$R/eval_${1}_$ST.json > ../../$O/$R/eval_${1}_$ST.log 2>&1 || log "eval $1 FAILED"
  log "eval $1: $(python3 -c "import json;r=json.load(open('../../$O/$R/eval_${1}_$ST.json'));print(sum(x['success'] for x in r),'/',len(r))")"
}
ev dmt 30 & P1=$!
ev frozen 30 & P2=$!
wait $P1 $P2
ev teacher 20
wait
log "all done"
