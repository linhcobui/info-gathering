#!/usr/bin/env bash
# RMBench observe_and_pickup, ~200 verified demos (user go 2026-12-06): wait for collection -> replay-check the new
# demos under eval rules -> manifest of good episodes -> DINO + SD3 caches (data/rmbench/op200_dino) -> R0 -> the
# usual chain (calib, KL anneal, DMT every stage, rule B, probes) via scripts/rmb_chain.sh.
#   nohup bash scripts/rmb200_chain.sh > outputs/rmb_mem/chain200.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore::UserWarning PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=data/rmbench; C=$D/op200_dino; R0=r0_200_s0; KL=kl_200_s0
log() { echo "[$(date '+%F %T')] $*"; }

[ "${SKIP_WAIT:-0}" = 1 ] || until grep -q "ALL DONE" $D/demos/chain.log 2>/dev/null && ! pgrep -f rmbench_check_demos.py >/dev/null; do sleep 60; done
while pgrep -f rmbench_check_demos.py >/dev/null; do sleep 30; done   # let running checks finish
log "collection done"
chk() {  # $1 gpu, $2 seed-start
  local dir=$(ls -d $D/demos/s$2/*/observe_and_pickup/aloha_agilex)
  for try in 1 2 3 4 5; do       # resumes from the json; a sim crash (GPU memory full) just retries
    [ "$(python3 -c "import json,os;f='$D/check/s$2_0.json';print(len(json.load(open(f))) if os.path.exists(f) else 0)")" = 60 ] && return
    (cd submodules/rmbench && CUDA_VISIBLE_DEVICES=$1 pixi run -e rmbench python ../../scripts/rmbench_check_demos.py \
       --dir ../../$dir --out ../../$D/check/s$2_0.json >> ../../$D/check/s$2_0.log 2>&1)
  done
}
chk 0 1000 & sleep 60; chk 0 2000 & sleep 60; chk 1 3000 & wait
chk 1 1000; chk 1 2000; chk 1 3000   # anything a crash left unchecked
log "checks done"
SRC=""
SRC="$SRC --src submodules/rmbench/data/demo_clean/observe_and_pickup/aloha_agilex:$D/check/demo_clean_*.json"
for s in 1000 2000 3000; do
  dir=$(ls -d $D/demos/s$s/*/observe_and_pickup/aloha_agilex); SRC="$SRC --src $dir:$D/check/s${s}_*.json"
done
python3 scripts/rmbench_manifest.py $SRC --out $D/op_manifest.json || { log "manifest FAILED"; exit 1; }
TMAX=$(python3 -c "import json;print(max(160, max(e['T'] for e in json.load(open('$D/op_manifest.json'))['episodes']) + 6))")
log "t_max $TMAX"

pixi run -e rmbench python scripts/cache_dino_rmbench.py --manifest $D/op_manifest.json --out $C --device cuda:1 \
  > $D/op200_dino.log 2>&1 || { log "dino cache FAILED"; exit 1; }
pixi run -e rmbench python scripts/cache_sd3_rmbench.py frames $C > $D/op200_sd3.log 2>&1 && \
  pixi run python scripts/cache_sd3_rmbench.py encode $C >> $D/op200_sd3.log 2>&1 || { log "sd3 cache FAILED"; exit 1; }
log "caches done: $(python3 -c "import json;m=json.load(open('$C/meta.json'));print(len(m['files']),'eps',m['n_frames'],'frames')")"

mkdir -p outputs/rmb_mem/$R0
pixi run python scripts/rmb_mem.py train --name $R0 --cache $C --t-max $TMAX --steps 20000 --device cuda:0 \
  > outputs/rmb_mem/$R0/train.log 2>&1 || { log "R0 FAILED"; exit 1; }
log "R0 done"
R0=$R0 KL=$KL DARGS="--cache $C --t-max $TMAX" bash scripts/rmb_chain.sh
log "all done"
