#!/usr/bin/env bash
# Memory Maze 9x9: our own equivalent of the official 29k-episode training set -> DreamerV3 TBTT baseline.
#   generate data/memmaze9_train.zarr (policy calibrated to the official data, OSMesa CPU rendering: EGL failed on the
#   shared GPUs, 64-frame rgb chunks); restarts with --resume after a crash (episodes are deterministic per seed),
#   then train configs/dreamer/train_memmaze9_tbptt48.yaml (eval = the official eval set data/memmaze9_off_eval.zarr).
#   nohup bash scripts/memmaze9_chain.sh > logs/memmaze/chain.log 2>&1 &
G="--size 9 --episodes 29000 --seed 0 --noise 0.02 --noise-no-noop --turn-thr 1.3 --fwd-thr 0.065 --rgb-chunk 64 --workers 30"
for try in $(seq 1 20); do
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa nice -n 19 pixi run python scripts/generate_memmaze.py $G --resume --out data/memmaze9_train.zarr \
    2>&1 | grep --line-buffered -v "Cannot set velocity"
  pixi run python -c "import zarr, sys; sys.exit(0 if zarr.open_group('data/memmaze9_train.zarr', 'r').attrs.get('complete') else 1)" && break
  echo "generator stopped, resuming ($try) $(date)"; sleep 30
done
echo "generated $(date)"
pixi run train-wm --config-name train_memmaze9_tbptt48
echo "TRAIN_DONE $(date)"
