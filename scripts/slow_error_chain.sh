#!/bin/bash
# docs/SLOW_ERROR.md stages 0-2 + scoring, all on the 3060 Ti (cuda:1)
cd "$(dirname "$0")/.."
set -e
for step in bench linear deep jepa score; do
  echo "=== $step $(date)"
  pixi run python scripts/slow_error.py $step --device cuda:1 2>&1 | grep -v -i "warn\|accelerate\|pip install" | grep -v '^```$' | grep -v '^\.$'
done
echo "=== done $(date)"
