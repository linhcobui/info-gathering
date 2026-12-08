#!/usr/bin/env bash
# DreamerV3 shell-game baseline, end to end, in one background job:
#   1. detector check on the real 64 px frames of every store it uses (must be 100% correct, else stop):
#      the training store and the periodic-eval store (v1 detector at the logged lifts) and the final-eval
#      store (eval v2: the three real branches)
#   2. train (configs/dreamer/$CONFIG.yaml; periodic cheap eval + checkpoints, wandb)
#   3. final eval: eval v2 on all 1,831 episodes of data/shellgame_eval_v2.zarr (scripts/eval_shellgame.py --v2,
#      docs/SHELLGAME_DATA.md section 5) -> CSVs + plot + examples + wandb, in $LOGDIR/eval_shellgame/v2_all.
#      FINAL_EVAL=v1 runs the superseded v1 eval instead (EVAL_ZARR default data/shellgame_eval.zarr, final_all).
#
#   0-3 run:  STEPS=85000 BATCH=64 SEED=0 bash scripts/dreamerv3_shellgame_chain.sh [extra hydra overrides]
#   0-5 run:  STEPS=85000 BATCH=64 SEED=0 CONFIG=train_shellgame05 bash scripts/dreamerv3_shellgame_chain.sh
# The training store, the periodic-eval store and the logdir root default to the config's own values
# (TRAIN_ZARR, PERIODIC_EVAL_ZARR, LOGDIR override them).
# Resume a crashed run: LOGDIR=<its run dir> RESUME=auto [CONFIG=...] bash scripts/dreamerv3_shellgame_chain.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PIXI=${PIXI:-$HOME/.pixi/bin/pixi}
STEPS=${STEPS:?set STEPS}
BATCH=${BATCH:?set BATCH}
SEED=${SEED:-0}
CONFIG=${CONFIG:-train_shellgame}
FINAL_EVAL=${FINAL_EVAL:-v2}
case "$FINAL_EVAL" in
  v2) EVAL=${EVAL_ZARR:-data/shellgame_eval_v2.zarr}; V2=(--v2); FINAL_TAG=v2_all ;;
  v1) EVAL=${EVAL_ZARR:-data/shellgame_eval.zarr}; V2=(); FINAL_TAG=final_all ;;
  *) echo "FINAL_EVAL must be v2 or v1"; exit 1 ;;
esac

# the config's training store, periodic-eval store and logdir root (logdir/world_model/<name>), from Hydra
read -r CFG_TRAIN CFG_PERIODIC CFG_ROOT < <("$PIXI" run python - "$CONFIG" <<'PY'
import sys
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(str(Path("configs/dreamer").resolve()), version_base=None):
    cfg = compose(sys.argv[1])
OmegaConf.resolve(cfg)
print(cfg.data.zarr_path, cfg.periodic_eval.fn.zarr_path, Path(cfg.logdir).parent)
PY
)
[ -n "${CFG_ROOT:-}" ] || { echo "could not compose configs/dreamer/$CONFIG.yaml"; exit 1; }
TRAIN=${TRAIN_ZARR:-$CFG_TRAIN}
PERIODIC=${PERIODIC_EVAL_ZARR:-$CFG_PERIODIC}
LOGDIR=${LOGDIR:-$CFG_ROOT/$(date +%Y-%m-%d_%H-%M-%S)_seed${SEED}}
RESUME=${RESUME:-null}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$LOGDIR/detector"
echo "config $CONFIG | logdir $LOGDIR | steps $STEPS | batch $BATCH | seed $SEED | $(git rev-parse --short HEAD)"
echo "train $TRAIN | periodic eval $PERIODIC | final eval $FINAL_EVAL on $EVAL"

require_complete() {
  "$PIXI" run python -c "import zarr,sys; z=zarr.open_group('$1','r'); sys.exit(0 if z.attrs.get('complete') else 1)" \
    || { echo "$1 is not complete"; exit 1; }
}
for store in "$TRAIN" "$PERIODIC"; do
  require_complete "$store"
  "$PIXI" run python scripts/eval_shellgame.py --detector-only --zarr "$store" --out "$LOGDIR/detector"
done
require_complete "$EVAL"
if [ "$FINAL_EVAL" = v2 ]; then
  "$PIXI" run python scripts/eval_shellgame.py --v2 --detector-only --zarr "$EVAL" \
    | tee "$LOGDIR/detector/detector_$(basename "$EVAL" .zarr).json"
elif [ "$EVAL" != "$PERIODIC" ]; then
  "$PIXI" run python scripts/eval_shellgame.py --detector-only --zarr "$EVAL" --out "$LOGDIR/detector"
fi

"$PIXI" run python scripts/train_world_model.py --config-name "$CONFIG" \
  logdir="$LOGDIR" seed="$SEED" trainer.steps="$STEPS" loader.batch_size="$BATCH" trainer.resume="$RESUME" \
  data.zarr_path="$TRAIN" periodic_eval.fn.zarr_path="$PERIODIC" "$@"

"$PIXI" run python scripts/eval_shellgame.py ${V2[@]+"${V2[@]}"} --checkpoint "$LOGDIR/checkpoints/wm_latest.pt" \
  --zarr "$EVAL" --out "$LOGDIR/eval_shellgame/$FINAL_TAG"
echo "done: $LOGDIR/eval_shellgame/$FINAL_TAG"
