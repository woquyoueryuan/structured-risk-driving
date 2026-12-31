#!/usr/bin/env bash
# Stream-download all 10 official nuScenes v1.0-trainval keyframe archives (Asia CloudFront),
# extract ONLY surround camera keyframes (samples/CAM_*) into data/nuscenes/, and remove
# each .tgz after verified extraction to keep peak disk usage minimal (~25 GB final).
set -euo pipefail

BASE_URL="https://d36yt3mvayqw5m.cloudfront.net/public/v1.0"
DL_DIR="data/downloads/trainval_kf"
OUT_DIR="data/nuscenes"
MARK_DIR="${DL_DIR}/.done"
mkdir -p "${DL_DIR}" "${OUT_DIR}" "${MARK_DIR}"

download_and_extract_part() {
  local idx="$1"
  local tag
  tag=$(printf "%02d" "${idx}")
  local fname="v1.0-trainval${tag}_keyframes.tgz"
  local mark="${MARK_DIR}/${fname}.done"
  if [ -f "${mark}" ]; then
    echo "[trainval] Part ${tag}/10 already extracted, skipping."
    return 0
  fi

  local out_tgz="${DL_DIR}/${fname}"
  echo "[trainval] Downloading Part ${tag}/10 (${fname})..."
  curl -L -C - --retry 25 --retry-delay 5 --retry-all-errors --speed-time 30 --speed-limit 10240 \
    -o "${out_tgz}" "${BASE_URL}/${fname}"

  echo "[trainval] Extracting camera keyframes from Part ${tag}/10..."
  tar -xzf "${out_tgz}" -C "${OUT_DIR}" --wildcards 'samples/CAM_*'
  rm -f "${out_tgz}"
  touch "${mark}"
  local n_jpg
  n_jpg=$(find "${OUT_DIR}/samples" -type f -name '*.jpg' 2>/dev/null | wc -l)
  echo "[trainval] Part ${tag}/10 DONE! Cumulative camera keyframes on disk: ${n_jpg}"
}

export -f download_and_extract_part
export BASE_URL DL_DIR OUT_DIR MARK_DIR

# Run 2 parts concurrently to saturate CloudFront Asia bandwidth cleanly without excess disk/RAM.
for pair in "1 2" "3 4" "5 6" "7 8" "9 10"; do
  pids=()
  for p in ${pair}; do
    download_and_extract_part "${p}" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do
    wait "${pid}"
  done
done

echo "[trainval] ALL 10/10 parts downloaded and camera keyframes extracted!"
find "${OUT_DIR}/samples" -maxdepth 1 -mindepth 1 -type d -exec sh -c 'echo "$(basename "$1"): $(ls -1 "$1" | wc -l) files"' _ {} \; | sort
df -h "${OUT_DIR}"
