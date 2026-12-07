#!/usr/bin/env bash
set -euo pipefail
URL='https://zenodo.org/api/records/6319979/files/PHYTMO.zip/content'
OUT="${KNEEPAD_ROOT:-kneepad_project}/data/phytmo/raw'
SIZE=3694420037
N=12
mkdir -p "$OUT/parts"
for i in $(seq 0 $((N-1))); do
  start=$((SIZE*i/N)); end=$((SIZE*(i+1)/N-1))
  curl -L --fail --retry 5 --retry-delay 3 -C - -H "Range: bytes=${start}-${end}" -o "$OUT/parts/part_${i}" "$URL" > "$OUT/parts/part_${i}.log" 2>&1 &
done
wait
for i in $(seq 0 $((N-1))); do cat "$OUT/parts/part_${i}"; done > "$OUT/PHYTMO.parallel.zip"
md5sum "$OUT/PHYTMO.parallel.zip" > "$OUT/PHYTMO.parallel.zip.md5"
