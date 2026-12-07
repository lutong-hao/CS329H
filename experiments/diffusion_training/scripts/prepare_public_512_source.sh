#!/usr/bin/env bash
# Build the public parent pool and cache the pinned models without training a 256px model.
set -euo pipefail
if [[ $# != 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  echo "Usage: bash scripts/prepare_public_512_source.sh WORK_DIRECTORY"
  echo "Use Python 3.10/3.11 with the training requirements installed. Reuse the directory to resume."
  [[ $# == 1 && ( "$1" == "-h" || "$1" == "--help" ) ]] && exit 0
  exit 2
fi
mkdir -p "$1"
work=$(cd "$1" && pwd -P)
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-$work/huggingface}"
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=0

index="$work/public-source-index.json"
metadata="$work/metadata"
bank="$work/public5k-bank"
final="$work/public5k-finalized-min14"
source_dir="$work/public5k-inputs-256"
python -m distillation.public_banks index --output "$index"
python -m distillation.public_banks metadata --metadata-cache "$metadata" --source-index "$index" \
  --max-transfer-gib "${PUBLIC_METADATA_TRANSFER_GIB:-1}"
python -m distillation.public_banks plan --output "$bank" --metadata-cache "$metadata" --source-index "$index" \
  --train-prompts 5000 --eval-prompts 500 --min-teacher-images 16 --max-teacher-images 32 --seed 329
# The original 16-image metadata minimum predates decoded-pixel deduplication.
# Preserve the selected prompts, then apply the recorded 14-image post-decode floor.
python -m distillation.public_banks materialize --output "$bank" --download-only \
  --max-transfer-gib "${PUBLIC_IMAGE_TRANSFER_GIB:-400}"
python -m distillation.public_banks finalize-cached --output "$bank" --finalized-output "$final" \
  --min-teacher-images 14
python -m distillation.experiment --config distillation/configs/public5k64-inputs-256-min14-fp32.json \
  --output "$source_dir" --manifest "$final/data/comparisons.jsonl" --images "$bank/data" \
  --allow-unlabeled --train-pairs 5000 --eval-pairs 500 --eval-samples 4 --updates 625 \
  --max-rows 1000000 --precision fp32 --prepare-only --resume
echo "Public input bank: $source_dir"
echo "Pinned base models: $HF_HOME"
