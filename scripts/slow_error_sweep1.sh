#!/bin/bash
cd "$(dirname "$0")/.."
for cfg in "--tau 0.3 --n-hard 16 --d 64" "--tau 0.2 --n-hard 16 --d 128" "--tau 0.5 --n-hard 32 --d 64"; do
  echo "=== $cfg $(date)"
  pixi run python scripts/slow_error_loop.py pcontrast --batch 256 --dt 5 --steps 20000 $cfg 2>&1 | grep "'step'\|pool" | tail -2
done
