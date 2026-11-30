#!/usr/bin/env bash
set -euo pipefail
cd /opt/pickscore-pilot
export HF_HOME=/opt/pickscore-pilot/hf-cache
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
task_python=''
for candidate in /opt/pytorch/bin/python /opt/conda/bin/python /usr/local/bin/python3 /usr/bin/python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import sys, torch; assert sys.version_info >= (3,10); assert torch.cuda.is_available()' 2>/dev/null; then
    task_python="$candidate"; break
  fi
done
test -n "$task_python"
"$task_python" -m venv --system-site-packages --without-pip pilot-env
task_python=pilot-env/bin/python
"$task_python" -c 'import torch, torchvision; print("torch=="+torch.__version__); print("torchvision=="+torchvision.__version__)' > runtime-constraints.txt
timeout --signal=TERM --kill-after=15s 12m "$task_python" -m pip install -c runtime-constraints.txt -r distillation/requirements.txt
"$task_python" -m pip freeze > output/packages.txt
nvidia-smi > output/nvidia-smi.txt
timeout --signal=TERM --kill-after=15s 30m "$task_python" -m distillation.gce_benchmark prepare
timeout --signal=TERM --kill-after=15s 50m "$task_python" -m distillation.gce_benchmark geometry
# Check actual CUDA replay/finite differences before timing larger optimizer updates.
timeout --signal=TERM --kill-after=15s 15m "$task_python" -m distillation.controlled_diagnostic \
  --source output/source --output output/numerical-check --mode selective --student-samples 2 \
  --prompts 1 --updates 1 --numerics --evaluate-every 1 --gradient-every 1
# Use the real trainer: four distinct prompts, eight fresh student samples each.
timeout --signal=TERM --kill-after=15s 35m "$task_python" -m distillation.gce_benchmark train
"$task_python" - <<'PY'
import json, statistics, torch
from pathlib import Path
root=Path('output/source')
steps=[json.loads(s) for s in (root/'train.jsonl').read_text().splitlines()]
timings=json.loads((root/'geometry-timings.json').read_text())
steady=steps[2:]
assert len(steady)>=4 and all(len(set(s['prompt_ids']))==4 for s in steps)
assert all(s['parameter_delta_l2']>0 for s in steps)
result=dict(status='complete', diagnostic_only=True, warmup_updates_excluded=2,
  gpu=torch.cuda.get_device_name(0), precision=json.loads((root/'resolved-config.json').read_text())['precision'],
  optimizer_updates=len(steps), prompts_per_update=4, student_images_per_prompt=8, teacher_images_per_prompt=64,
  median_update_seconds=statistics.median(s['step_seconds'] for s in steady),
  slowest_update_seconds=max(s['step_seconds'] for s in steady),
  maximum_peak_cuda_gib=max(s['peak_cuda_gib'] for s in steps),
  median_teacher_image_seconds=statistics.median(t['teacher_seconds']/t['teacher_images'] for t in timings[1:]),
  median_student_anchor_seconds=statistics.median(t['student_seconds']/t['student_anchors'] for t in timings[1:]),
  limitations=['Small prompt subset measures throughput, not convergence or full-bank geometry stability.',
              '256px, 10 DDIM steps, gradients through final 8 steps; timings do not apply to 512px/30 steps.'])
Path('output/throughput-report.json').write_text(json.dumps(result,indent=2))
print('THROUGHPUT_REPORT',json.dumps(result),flush=True)
PY
