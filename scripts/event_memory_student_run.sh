#!/usr/bin/env bash
# Student test run (2026-11-12): raised-cosine and 3-frame-box targets, 50 Qwen-labelled training episodes, cuda:1.
set -euo pipefail
cd "$(dirname "$0")/.."
for t in cos box; do
  echo "[$(date '+%F %T')] train $t"
  pixi run python scripts/event_memory_student.py train --target $t --tag $t --device cuda:1 > logs/event_memory_student_$t.log 2>&1
done
echo "[$(date '+%F %T')] done"
