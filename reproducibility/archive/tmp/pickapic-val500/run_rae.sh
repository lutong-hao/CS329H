#!/bin/bash
set -euo pipefail
cd /home/gabrielvisotsky/pickapic-val500-20261205
p=/opt/siglip-attention/env/bin/python
mkdir -p output/preference/pickapic-validation-all500 output/preference/rae-pickapic-validation rae-clip-cache
tar -xf rae-inputs.tar -C output/preference/rae-pickapic-validation
find output/preference/rae-pickapic-validation -type f -name "._*" -delete
export PYTHONPATH="$PWD/output/preference/rae-pickapic-validation"
export RAE_CLIP_CACHE="$PWD/rae-clip-cache"
export HF_HUB_DISABLE_XET=1
"$p" -u - <<'PY'
import hashlib, os
from huggingface_hub import hf_hub_download
from pathlib import Path
import open_clip
import torchvision
p = hf_hub_download('timm/vit_large_patch14_clip_224.openai','open_clip_model.safetensors',
                    revision='18d0535469bb561bf468d76c1d73aa35156c922b',cache_dir=os.environ['RAE_CLIP_CACHE'])
with Path(p).open('rb') as f:
    sha = hashlib.file_digest(f,'sha256').hexdigest()
assert sha == '9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e'
print('CLIP encoder weights verified; OpenCLIP', open_clip.__version__, flush=True)
PY
cache_ref="$RAE_CLIP_CACHE/models--timm--vit_large_patch14_clip_224.openai/refs"
mkdir -p "$cache_ref"
printf '%s' '18d0535469bb561bf468d76c1d73aa35156c922b' > "$cache_ref/main"
export HF_HUB_OFFLINE=1
"$p" -u "${2:-score_rae.py}" --shard "$1" --threads 4
