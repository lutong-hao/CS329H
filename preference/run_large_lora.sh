#!/bin/bash
set -euo pipefail
cd /opt/siglip-attention/large-attention-v1/code
export PYTHONPATH="$PWD:/opt/siglip-attention"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/opt/siglip-attention/large-attention-v1/hf-cache
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
python=/opt/siglip-attention/env/bin/python
"$python" prepare_large_attention.py
"$python" train_large_lora.py
