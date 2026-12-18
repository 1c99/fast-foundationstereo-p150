#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch the ETH3D low-res two-view training scenes the gates use into DIR (images and ground truth) and extract them.
# The data is used for evaluation only and never redistributed; check the ETH3D terms before use.
#   bash code/scripts/fetch_samples.sh [DIR]     # then FFS_ETH3D=DIR
set -euo pipefail
DIR="${1:-data/eth3d}"
mkdir -p "$DIR"
for f in two_view_training.7z two_view_training_gt.7z; do
  curl -fsSL "https://www.eth3d.net/data/$f" -o "$DIR/$f"
done
sha256sum -c - <<SUMS
cb7683a01ba037759f30b5a4f561d302453e20f1f7095cbdc51c8564b218224b  $DIR/two_view_training.7z
e440f7ec4444dfd2af33a44495f325a3aed06762432e2419277596ba7dcb9b40  $DIR/two_view_training_gt.7z
SUMS
python3 -c "import py7zr, sys; [py7zr.SevenZipFile(f).extractall(sys.argv[1]) for f in sys.argv[2:]]" \
  "$DIR" "$DIR/two_view_training.7z" "$DIR/two_view_training_gt.7z"
ls "$DIR" | head
