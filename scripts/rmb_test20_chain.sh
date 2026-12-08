#!/usr/bin/env bash
# RMBench conditional-rate test set (user 2026-12-07): 20 fresh demos (seeds 4000+, unseen by every memory run), replay-
# checked under eval rules, + caches for all 50 released demos (fit set) and the test demos.
#   nohup bash scripts/rmb_test20_chain.sh > data/rmbench/test20_chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore::UserWarning PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=data/rmbench; mkdir -p $D/demos $D/check
log() { echo "[$(date '+%F %T')] $*"; }
gpu() {  # a GPU with >= $1 MiB free (waits)
  while true; do
    for g in 0 1; do
      f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
      [ "$f" -ge "$1" ] && { echo $g; return; }
    done; sleep 30
  done
}
G=$(gpu 5000); log "collect on GPU $G"
(cd submodules/rmbench && CUDA_VISIBLE_DEVICES=$G pixi run -e rmbench python ../../scripts/rmbench_collect.py --n 20 \
   --seed-start 4000 --save ../../$D/demos/s4000 > ../../$D/demos/collect_s4000.log 2>&1) || { log "collect FAILED"; exit 1; }
DIR=$(ls -d $D/demos/s4000/*/observe_and_pickup/aloha_agilex); log "collected $(ls $DIR/data | wc -l)"
for try in 1 2 3 4 5; do
  n=$(python3 -c "import json,os;f='$D/check/s4000_0.json';print(len(json.load(open(f))) if os.path.exists(f) else 0)")
  [ "$n" = 20 ] && break
  G=$(gpu 5000)
  (cd submodules/rmbench && CUDA_VISIBLE_DEVICES=$G pixi run -e rmbench python ../../scripts/rmbench_check_demos.py \
     --dir ../../$DIR --out ../../$D/check/s4000_0.json >> ../../$D/check/s4000_0.log 2>&1)
done
python3 scripts/rmbench_manifest.py --src $DIR:$D/check/s4000_*.json --out $D/optest_manifest.json || exit 1
G=$(gpu 3000)
pixi run -e rmbench python scripts/cache_dino_rmbench.py --out $D/op50_dino --device cuda:$G > $D/op50_dino.log 2>&1 && \
pixi run -e rmbench python scripts/cache_dino_rmbench.py --manifest $D/optest_manifest.json --out $D/optest_dino --device cuda:$G > $D/optest_dino.log 2>&1 || { log "dino FAILED"; exit 1; }
for c in op50_dino optest_dino; do
  pixi run -e rmbench python scripts/cache_sd3_rmbench.py frames $D/$c > $D/${c}_sd3.log 2>&1 && \
  pixi run python scripts/cache_sd3_rmbench.py encode $D/$c >> $D/${c}_sd3.log 2>&1 || { log "sd3 $c FAILED"; exit 1; }
done
log "caches done"
