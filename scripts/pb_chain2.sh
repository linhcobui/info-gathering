#!/usr/bin/env bash
# press_button, rate-limited decoder view (docs/PRESS_BUTTON.md §5). Pre-declared selection rules, all on the
# VALIDATION demos (seeds 4000-4019); the final test demos (seeds 5000-5019) and the sim eval are only scored, never
# used to choose:
#   1. view rate: the R0 checkpoint (view_beta annealed x1.25 / 500 steps) with the lowest validation policy loss
#      (slot 0, all frames, own memory);
#   2. memory rate: the KL-anneal stage (lam x1.5 / 1000 steps) with the lowest validation policy loss;
#   3. DMT (GRU) on that stage; the sim eval (official protocol) compares carried b with frozen b.
#   nohup bash scripts/pb_chain2.sh > outputs/pb_mem/chain2.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
DEV=cuda:0; O=outputs/pb_mem; R0=pb_r0v_s0; R=pb_klv_s0
VAL="--cache data/rmbench/pbtest_dino --ann data/rmbench/pbtest_annotation.json"
log() { echo "[$(date '+%F %T')] $*"; }
until grep -q "^done" $O/$R0/train.log; do sleep 30; done
log "R0 done"
for f in $O/$R0/ckpt_*.pt; do
  [ -f ${f%.pt}.diag_val.json ] || pixi run python scripts/pb_diag.py --ckpt $f $VAL --tag val --device $DEV > /dev/null 2>&1
done
BEST=$(python3 - <<'EOF'
import json, glob, re
rows = []
for f in glob.glob("outputs/pb_mem/pb_r0v_s0/ckpt_*.diag_val.json"):
    d = json.load(open(f)); s = int(re.findall(r"ckpt_(\d+)", f)[0])
    rows.append((d["own"]["all"], s, d))
rows.sort()
with open("outputs/pb_mem/pb_r0v_s0/select_view.json", "w") as fh:
    json.dump([dict(step=s, **{k: v for k, v in d.items()}) for _, s, d in sorted(rows, key=lambda r: r[1])], fh, indent=1)
print(f"ckpt_{rows[0][1]}")
EOF
)
log "view pick $BEST"
VB=$(python3 -c "import torch;print(torch.load('$O/$R0/$BEST.pt',map_location='cpu',weights_only=False)['extra']['view_beta'])" 2>/dev/null \
     || pixi run python -c "import torch;print(torch.load('$O/$R0/$BEST.pt',map_location='cpu',weights_only=False)['extra']['view_beta'])")
log "view_beta $VB"
pixi run python scripts/pb_mem.py calib --name $R0 --init-ckpt $BEST.pt --view-bottleneck 32 --device $DEV > $O/$R0/calib_$BEST.log 2>&1 \
  || { log "calib FAILED"; exit 1; }
log "calib $(tail -1 $O/$R0/calib_$BEST.log)"
mkdir -p $O/$R
pixi run python scripts/pb_mem.py train --name $R --init-from $R0 --init-ckpt $BEST.pt --anneal --view-bottleneck 32 \
  --view-fixed $VB --lam-factor 1.5 --stage-steps 1000 --n-stages 24 --device $DEV > $O/$R/train.log 2>&1 \
  || { log "anneal FAILED"; exit 1; }
log "anneal done"
for f in $O/$R/stage_*.pt; do
  pixi run python scripts/pb_diag.py --ckpt $f $VAL --tag val --device $DEV > /dev/null 2>&1
done
ST=$(python3 - <<'EOF'
import json, glob, re
rows = []
for f in glob.glob("outputs/pb_mem/pb_klv_s0/stage_*.diag_val.json"):
    d = json.load(open(f)); s = re.findall(r"stage_(\w+)\.diag", f)[0]
    rows.append((d["own"]["all"], s, d))
rows.sort()
json.dump([dict(stage=s, **d) for _, s, d in rows], open("outputs/pb_mem/pb_klv_s0/select_stage.json", "w"), indent=1)
print(rows[0][1])
EOF
)
log "stage pick $ST"
STAGES=$(ls $O/$R/stage_*.pt | sed 's/.*stage_\(.*\)\.pt/\1/' | tr '\n' ' ')
pixi run python scripts/pb_probe.py --run $R --stages $STAGES --test-cache data/rmbench/pbtest_dino \
  --test-ann data/rmbench/pbtest_annotation.json --device $DEV > $O/$R/probe_val.log 2>&1 || log "probe FAILED"
pixi run python scripts/pb_dmt.py --run $R --stage $ST --device $DEV > $O/$R/dmt_$ST.log 2>&1 || { log "DMT FAILED"; exit 1; }
pixi run python scripts/pb_probe.py --run $R --dmt $ST --test-cache data/rmbench/pbtest_dino \
  --test-ann data/rmbench/pbtest_annotation.json --device $DEV > $O/$R/probe_dmt_$ST.log 2>&1 || log "probe dmt FAILED"
log "DMT $ST done"
# sim phase: resume the paused final-test collectors (paused so RT rendering does not stall training)
[ -f $O/collector_pids.txt ] && kill -CONT $(cat $O/collector_pids.txt) 2>/dev/null
log "collectors resumed"
(  # final test set (seeds 5000-5019): scored once, after every choice above was made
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
for arm in dmt frozen teacher; do
  CUDA_VISIBLE_DEVICES=0 pixi run -e rmbench python ../../scripts/pb_eval.py --run $R --stage $ST --arm $arm --n 50 \
    --out ../../$O/$R/eval_${arm}_$ST.json > ../../$O/$R/eval_${arm}_$ST.log 2>&1 || log "eval $arm FAILED"
  log "eval $arm: $(python3 -c "import json;r=json.load(open('../../$O/$R/eval_${arm}_$ST.json'));print(sum(x['success'] for x in r),'/',len(r))")"
done
wait
log "all done"
