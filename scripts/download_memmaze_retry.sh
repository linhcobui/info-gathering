#!/usr/bin/env bash
# After the first download pass, re-run it (it skips finished files) every 30 min until all 11 zips are done
# (Google Drive "too many users" quota on some parts), at most 60 passes (30 h: Drive says the quota can take up to 24 h).
while pgrep -f "bash scripts/download_memmaze_official.sh" >/dev/null; do sleep 60; done
for pass in $(seq 1 60); do
  n=$(ls data/memmaze9_official_zips/*.done 2>/dev/null | wc -l)
  echo "pass $pass: $n/11 done $(date)"
  [ "$n" -ge 11 ] && break
  sleep 1800
  bash scripts/download_memmaze_official.sh
done
echo RETRY_DONE
