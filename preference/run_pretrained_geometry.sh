#!/bin/bash
set -euo pipefail
cd /opt/siglip-attention
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
env/bin/python - <<'PY'
import torch
from pretrained_geometry import spectrum
torch.manual_seed(329)
g=torch.randn(13,7,dtype=torch.float64)
small=torch.linalg.eigvalsh(g.T@g/13)
dual=torch.linalg.eigvalsh(g@g.T/13)[-7:]
assert torch.allclose(small,dual,atol=1e-12)
g=torch.randn(1,7,dtype=torch.float64).repeat(13,1)
s=spectrum(g@g.T/13)
assert abs(s['participation_ratio']-1)<1e-10
assert abs(s['mean_gradient_energy_fraction']-1)<1e-10
print('SPECTRUM_MATH_CHECKS_PASS',flush=True)
PY
env/bin/python pretrained_geometry.py --model imagereward --anchors 1024 --batch 2
env/bin/python pretrained_geometry.py --model pickscore --anchors 1024 --batch 2
touch pretrained-geometry/success
echo PRETRAINED_GEOMETRY_COMPLETE
