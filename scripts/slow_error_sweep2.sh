#!/bin/bash
cd "$(dirname "$0")/.."
for cfg in "--tau 1.0 --n-hard 32 --dt 5 --steps 20000" "--tau 0.5 --n-hard 64 --dt 5 --steps 40000" "--tau 0.5 --n-hard 32 --dt 2 --steps 20000"; do
  echo "=== $cfg $(date)"
  pixi run python scripts/slow_error_loop.py pcontrast --batch 256 --d 64 $cfg 2>&1 | grep "'step'\|pool" | tail -2
done
