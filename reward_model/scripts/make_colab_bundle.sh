#!/usr/bin/env bash
# Zip the code + the selected pair table for Colab.
# Upload the resulting zip to Google Drive at:  MyDrive/spot_diffusion/spot_colab_bundle.zip
#
#   bash scripts/make_colab_bundle.sh                 # uses data/pickapic
#   bash scripts/make_colab_bundle.sh data/pickapic_small
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_DIR="${1:-data/pickapic}"
OUT="outputs/spot_colab_bundle.zip"

for f in "$DATA_DIR/pairs.parquet" "$DATA_DIR/heldout_prompts.parquet"; do
  [[ -f "$f" ]] || { echo "missing $f: run scripts/prepare_pickapic.py first"; exit 1; }
done

rm -f "$OUT"
zip -qr "$OUT" pyproject.toml README.md configs spot scripts \
  "$DATA_DIR/pairs.parquet" "$DATA_DIR/heldout_prompts.parquet" "$DATA_DIR/stats.json" \
  -x '*/__pycache__/*' '*.pyc'
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
echo "upload it to Google Drive as: MyDrive/spot_diffusion/spot_colab_bundle.zip"
