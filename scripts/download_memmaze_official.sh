#!/usr/bin/env bash
# Download the official Memory Maze 9x9 offline dataset (Pasukonis et al. 2022) from its Google Drive folder
# 1RcnkTZVwEHnAQeEuw7X8Y1RPSmrFLDFB: eval.zip (1k eps) + train-part0..9.zip (~2.9k eps each), 4 files at a time.
#   bash scripts/download_memmaze_official.sh > logs/memmaze/download.log 2>&1
set -u
OUT=data/memmaze9_official_zips
mkdir -p $OUT
declare -A IDS=(
  [eval]=18YPeLnu_TkVx7r4mZjeQ9gSMPEI-jtiP
  [train-part0]=1EdWafDjZG3VUo7CXTERx7fTx4IqWWNvC [train-part1]=1Kyn8seqBiU8drJ8uyS2RSgeefLatUCzi
  [train-part2]=1FaxOJJu6hbPjkab5dtCu-QWxMVDEcj5T [train-part3]=1S6G-knZUG2V0Jhobseb_2-_V5n2jhVMS
  [train-part4]=1br0-EZfh4aTY5E66_m-PXR9i0v1IA1-8 [train-part5]=17ZGVQ8fGVv9FlEQiLy-j_M9r4NlABY3i
  [train-part6]=10vPLCDjv4AC35TkdwAkgUrrAvAhIQJ9v [train-part7]=1vebIvddC4UG78YSpbGTJlr-Hl1ScZeGV
  [train-part8]=1KmVoAofGWnwBJ0EqClYqWNBzENMA8riE [train-part9]=1N4eiw0DV-HrxWSkhRDmBV6skGTiOUz5B
)
get() {
  local name=$1 id=$2
  if [ -f $OUT/$name.zip.done ]; then echo "skip $name"; return; fi
  for try in 1 2 3 4 5; do
    pixi exec --spec gdown --spec python=3.11 gdown --continue "$id" -O $OUT/$name.zip && unzip -tq $OUT/$name.zip >/dev/null \
      && { touch $OUT/$name.zip.done; echo "done $name $(du -h $OUT/$name.zip | cut -f1)"; return; }
    echo "retry $name ($try)"; sleep 60
  done
  echo "FAILED $name"
}
export -f get; export OUT
for name in eval train-part0 train-part1 train-part2 train-part3 train-part4 train-part5 train-part6 train-part7 train-part8 train-part9; do
  echo "$name ${IDS[$name]}"
done | xargs -P 4 -n 2 bash -c 'get "$0" "$1"'
echo ALL_DONE
