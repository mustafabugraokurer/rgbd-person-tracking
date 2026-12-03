#!/usr/bin/env bash
# Download the TUM RGB-D sequence freiburg3_walking_xyz (~530 MB) into data/.
# Dataset: Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012.
# License: CC BY 4.0 (https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
set -euo pipefail
SEQ=${1:-rgbd_dataset_freiburg3_walking_xyz}
DATA_DIR="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"
if [ -f "$SEQ/rgb.txt" ]; then echo "already present: $DATA_DIR/$SEQ"; exit 0; fi
URL="https://cvg.cit.tum.de/rgbd/dataset/freiburg3/$SEQ.tgz"
echo "downloading $URL"
curl -L --fail -o "$SEQ.tgz" "$URL"
tar xzf "$SEQ.tgz"
rm "$SEQ.tgz"
echo "done: $DATA_DIR/$SEQ ($(wc -l < "$SEQ/rgb.txt") rgb entries)"
