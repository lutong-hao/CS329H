#!/usr/bin/env bash
set -euo pipefail
export CS329H_RUN_ROOT=/opt/cs329h64_continue
export CS329H_CONFIG=configs/cloud_64d_continue.json
export CS329H_RESULT_NAME=cloud_64d
export CS329H_ARCHIVE_NAME=results-cloud64d.tar.gz
export CS329H_REUSE_PYTHON=/opt/cs329h64/.venv/bin/python
export CS329H_JOB_HOURS=23.5
export CS329H_JOB_TIMEOUT_SECONDS=84600
mkdir -p "$CS329H_RUN_ROOT"
exec > >(tee -a "$CS329H_RUN_ROOT/job.log" /dev/ttyS0) 2>&1
if [[ -e "$CS329H_RUN_ROOT/launch.started" ]]; then
    echo "CS329H startup already ran; no retraining. VM remains available for retained results."
    exit 0
fi
touch "$CS329H_RUN_ROOT/launch.started"
#!/usr/bin/env bash
# Appended after the experiment archive is unpacked by build_cloud_bundle.py.
set -euo pipefail
cd "$CS329H_RUN_ROOT"
export DEBIAN_FRONTEND=noninteractive
export PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$CS329H_RUN_ROOT/.mplconfig"
export PYTHONDONTWRITEBYTECODE=1
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > "$CS329H_RUN_ROOT/job_exit_code.txt"
    if [[ -d results ]]; then
        tar -czf "$CS329H_RUN_ROOT/$CS329H_ARCHIVE_NAME" results job_exit_code.txt job.log || true
    fi
    echo "CS329H campaign stopped with exit code $status; checkpoints remain on the boot disk and VM stays running."
    sync
}
trap finish EXIT
echo "CS329H continuation bootstrap starting; generator gates are diagnostic"
echo '3c1b02f47e5a7d97df7415f7679120d9cfd07572ced799973d9c4533d301033f  /opt/cs329h64/experiment.tar.gz' | sha256sum -c -
tar -xzf /opt/cs329h64/experiment.tar.gz -C "$CS329H_RUN_ROOT"
cat > synthetic/cloud_campaign.py <<'CS329H_CAMPAIGN'
"""Run declared seeds sequentially, retaining failures and completed stages."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .run import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/cloud_128d.json')
    parser.add_argument('--output', default='results/cloud_128d')
    parser.add_argument('--max-hours', type=float, default=23.5,
                        help='Campaign budget; leaves the VM running when the job ends.')
    args = parser.parse_args()
    if not 0 < args.max_hours < float('inf'):
        parser.error('--max-hours must be positive and finite')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(args.config).read_text())
    started = time.monotonic()
    runs = []
    for seed in protocol['seeds']:
        remaining = args.max_hours * 3600 - (time.monotonic() - started)
        if runs and remaining < 1.25 * max(r['wall_seconds'] for r in runs) + 180:
            save_json(root / 'campaign.json', {'status': 'partial_time_budget', 'completed': runs,
                'next_seed': seed, 'note': 'Not enough time to start another seed conservatively.'})
            break
        save_json(root / 'campaign.json', {'status': 'running', 'active_seed': seed, 'completed': runs})
        result = subprocess.run([sys.executable, '-m', 'synthetic.highdim', '--seed', str(seed),
                                 '--config', args.config, '--output', str(root)])
        if result.returncode:
            save_json(root / 'campaign.json', {'status': 'stopped', 'failed_seed': seed,
                'exit_code': result.returncode, 'completed': runs, 'note': 'Inspect per-seed logs/readiness; no failed seed is discarded.'})
            return result.returncode
        summary = json.loads((root / f'seed{seed}/summary.json').read_text())
        runs.append({'seed': seed, 'wall_seconds': summary['wall_seconds'], 'peak_rss_mib': summary['peak_rss_mib']})
    else:
        save_json(root / 'campaign.json', {'status': 'complete', 'completed': runs,
                                         'wall_seconds': time.monotonic() - started})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
CS329H_CAMPAIGN
cat > "$CS329H_CONFIG" <<'CS329H_CONFIG_JSON'
{
  "seeds": [
    0,
    1,
    2
  ],
  "purpose": "User-authorized continuation of the 64D rank8 experiment. Generator fidelity metrics are reported without early stopping. Reuse completed seed0 recovery generators; keep all original failed-pilot records.",
  "base_config": {
    "seed": 0,
    "dim": 64,
    "rank": 8,
    "k": 8,
    "spectrum_power": 0,
    "catalog_size": 64,
    "style_radius": 1.5,
    "item_noise": 0.12,
    "student_style": [
      0.8,
      0.1,
      0.1
    ],
    "teacher_style": [
      0.33333334,
      0.33333333,
      0.33333333
    ],
    "beta_student": 0.35,
    "beta_teacher": 2.5,
    "train_contexts": 512,
    "val_contexts": 64,
    "test_contexts": 128,
    "eval_pairs": 8192,
    "reward_hidden": 512,
    "reward_steps": 12800,
    "reward_lr": 0.001,
    "teacher_hidden": 512,
    "teacher_depth": 3,
    "teacher_steps": 40000,
    "student_hidden": 256,
    "student_depth": 3,
    "student_steps": 30000,
    "pretrain_batch": 256,
    "pretrain_lr": 0.001,
    "sample_steps": 24,
    "anchors": 128,
    "teacher_bank": 256,
    "epsilon": 0.05,
    "adapt_steps": 1200,
    "adapt_lr": 0.0001,
    "prompts_per_step": 2,
    "samples_per_prompt": 32,
    "eval_samples": 128,
    "log_every": 800,
    "adapt_log_every": 200,
    "threads": 4
  },
  "preference_pairs": 200000,
  "reward_contexts": 2048,
  "reward_item_noise": 0.5,
  "teacher_budgets": [
    16,
    256
  ],
  "penalties": [
    0.1,
    1.0,
    10.0
  ],
  "ot_steps": [
    400,
    1200
  ],
  "dpo": {
    "betas": [
      1.0,
      10.0,
      100.0
    ],
    "learning_rates": [
      0.0001,
      0.0003
    ],
    "batch_pairs": 64,
    "timesteps": 1000,
    "validation_draws": 4,
    "steps": [
      400,
      1200,
      4000,
      12000
    ]
  },
  "validation_samples": 256,
  "eval_projections": 128,
  "preservation_cap": 0.01,
  "primary_teacher_target": 0.4,
  "generator_gate": {
    "max_style_tv": 0.15,
    "content_variance_ratio": [
      0.5,
      1.5
    ],
    "max_style_distance_ratio": 2.0
  },
  "selection": "At each update count and teacher budget, select lowest learned-subspace validation content mismatch subject to preservation <=0.01, otherwise lowest preservation then content and flag infeasibility. DPO also has native preference-NLL selection. All decisions precede test evaluation. Oracle reward-gradient audits are reported but do not filter methods or select checkpoints. Generator-readiness diagnostics never exclude a seed or stop this exploratory campaign; all diagnostics are retained.",
  "limits": "24-hour VM cap, 23.5-hour campaign budget; job completion/failure leaves the VM running. Outputs and failed pilots retained. Geometry remains frozen during adaptation.",
  "require_generator_ready": false
}
CS329H_CONFIG_JSON
python3 - <<'CS329H_CONTINUE'
import hashlib, json, shutil
from pathlib import Path
p=Path('synthetic/highdim.py')
s=p.read_text()
old="    log('readiness', passed=readiness['passed'], teacher_utility_gap=readiness['teacher_utility_gap'])\n    if not readiness['passed'] and not args.smoke:"
new="    gate_required = protocol.get('require_generator_ready', True) and not args.smoke\n    log('readiness', passed=readiness['passed'], gate_required=gate_required,\n        teacher_utility_gap=readiness['teacher_utility_gap'], diagnostics=readiness)\n    if not readiness['passed'] and gate_required:"
assert s.count(old)==1
s=s.replace(old,new)
old="        raise RuntimeError('Generator quality gate failed. Retained failed pilot; inspect readiness.json.')"
assert s.count(old)==1
s=s.replace(old,old+"\n    if not readiness['passed']:\n        log('readiness_warning', message='Generator diagnostics failed; continuing as configured.')")
p.write_text(s)
assert hashlib.sha256(p.read_bytes()).hexdigest() == '6b036a29eff4b5195fb240b1053b5d18c2cba325e15a16066d10e7d87017fc01'
src=Path('/opt/cs329h64_recovery/results/cloud_64d/seed0')
prior=json.loads((src/'protocol.json').read_text())
current=json.loads(Path('configs/cloud_64d_continue.json').read_text())
assert prior['base_config']==dict(current['base_config'],seed=0)
dest=Path('results/cloud_64d/seed0/checkpoints')
dest.mkdir(parents=True,exist_ok=True)
record={'source':str(src),'checkpoints':{},'original_readiness':json.loads((src/'readiness.json').read_text())}
for name in ['teacher.pt','student.pt']:
    source=src/'checkpoints'/name
    shutil.copy2(source,dest/name)
    record['checkpoints'][name]=hashlib.sha256(source.read_bytes()).hexdigest()
Path('results/cloud_64d/seed0/generator_provenance.json').write_text(json.dumps(record,indent=2)+'\n')
print('CS329H continuation: compatible seed0 generators copied; previous failed runs preserved.',flush=True)
print('CS329H previous readiness: '+json.dumps(record['original_readiness']),flush=True)
CS329H_CONTINUE
if [[ -n "$CS329H_REUSE_PYTHON" && -x "$CS329H_REUSE_PYTHON" ]]; then
    CS329H_PYTHON="$CS329H_REUSE_PYTHON"
else
    apt-get update -qq
    apt-get install -y --no-install-recommends python3-venv ca-certificates
    python3 -m venv .venv
    CS329H_PYTHON="$CS329H_RUN_ROOT/.venv/bin/python"
    "$CS329H_PYTHON" -m pip install --no-cache-dir 'pip<26'
    "$CS329H_PYTHON" -m pip install --no-cache-dir 'numpy==1.26.4' 'torch==2.2.2+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
    "$CS329H_PYTHON" -m pip install --no-cache-dir 'geomloss==0.2.6' 'matplotlib==3.9.2'
fi
"$CS329H_PYTHON" -m unittest discover -s tests -v
"$CS329H_PYTHON" -m synthetic.highdim --config "$CS329H_CONFIG" --seed 0 --smoke --output results/vm_smoke
# The separate Compute Engine runtime cap must be configured when deploying.
timeout --signal=TERM --kill-after=30s "$CS329H_JOB_TIMEOUT_SECONDS" "$CS329H_PYTHON" -m synthetic.cloud_campaign --config "$CS329H_CONFIG" --output "results/$CS329H_RESULT_NAME" --max-hours "$CS329H_JOB_HOURS"
