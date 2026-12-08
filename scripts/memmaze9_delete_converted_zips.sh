#!/usr/bin/env bash
# Disk guard for the 9x9 chain: once the converter has written a train part (its "finished_zip" line in
# logs/memmaze/chain.log), delete that train zip (the zarr store holds the same data; eval.zip is kept).
while true; do
  for z in $(grep -o '"finished_zip": "train-part[0-9]*.zip"' logs/memmaze/chain.log 2>/dev/null | cut -d'"' -f4); do
    [ -f data/memmaze9_official_zips/$z ] && rm -f data/memmaze9_official_zips/$z && echo "deleted $z $(date)"
  done
  grep -q "train converted" logs/memmaze/chain.log 2>/dev/null && break
  sleep 120
done
