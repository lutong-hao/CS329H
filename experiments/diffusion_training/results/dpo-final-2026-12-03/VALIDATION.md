# Verification and reproduction

The package uses [`snapshot_file` and `package`](../../scripts/public_training_handoff.py), which reuse the [privacy redactor](../../scripts/artifact_privacy.py). Source captures remain unchanged. Both final evaluation integrity receipts, all 21 files in their capture manifest, and 19 exported DPO training capture files were rechecked locally. The captured DPO configuration hash matches the final evaluation contract.

Generated previews in the evaluation capture were verified but omitted. No weights, optimizer/RNG states, geometry tensors, or image dataset is included. Checkpoint folders contain metadata only. The manifest distinguishes:

- `public_sha256`: published bytes, including gzip compression.
- `redacted_uncompressed_sha256`: decompressed public JSON/JSONL bytes.
- `private_snapshot_sha256`, `snapshot_sha256`, `original_sha256`: untouched packaging inputs; derived analyses/figures are labeled.
- Embedded experiment hashes: original experiment inputs, retained unchanged even when public serialization differs.

The original `evaluation-integrity.json` files remain historical receipts. Do not apply their hashes to privacy-edited public files and infer corruption from the expected mismatch. See [publication-verification.json](analysis/publication-verification.json).

Verify published files from the repository root:

```bash
python3 - <<'PYVERIFY'
import gzip, hashlib, json
from pathlib import Path
root = Path('results/dpo-final-2026-12-03')
manifest = json.loads((root / 'manifest.json').read_text())
for entry in manifest['files']:
    data = (root / entry['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest() == entry['public_sha256'], entry['path']
    assert len(data) == entry['public_bytes'], entry['path']
    if entry.get('compression') == 'gzip':
        raw = gzip.decompress(data)
        assert hashlib.sha256(raw).hexdigest() == entry['redacted_uncompressed_sha256']
print('All published file hashes verified.')
PYVERIFY
```

Read per-prompt/sample evaluation records:

```bash
python3 - <<'PYREAD'
import gzip, json
from pathlib import Path
path = Path('results/dpo-final-2026-12-03/evaluation-dpo-250/evaluation.jsonl.gz')
with gzip.open(path, 'rt') as stream:
    rows = [json.loads(line) for line in stream if line.strip()]
print('Prompts:', len(rows), 'Samples:', sum(len(row['samples']) for row in rows))
print('Mean gain:', sum(row['adapted_pickscore'] - row['original_pickscore'] for row in rows) / len(rows))
PYREAD
```

To rerun training, restore the shared private input bundle and use real local paths in a fresh configuration. Do not edit archived evidence or use redacted placeholders as executable configurations. The source must retain its matching 256px, strict-FP32, rank-8, shuffled-epoch settings and verified receipts.

```bash
python -m distillation.dpo prepare \
  --source PATH_TO_VERIFIED_MATCHED_INPUTS --output NEW_DPO_RUN \
  --pairing-policy bank_cover --preference-source pickscore \
  --updates 250 --accumulation-steps 4 --learning-rate 1e-5 \
  --beta 5000 --checkpoint-every 200
python -u -m distillation.dpo train --output NEW_DPO_RUN
```

Run a matched generated-image evaluation with the same frozen source and checkpoint:

```bash
python -u -m distillation.matched_evaluation \
  --source PATH_TO_VERIFIED_MATCHED_INPUTS \
  --adapter NEW_DPO_RUN/checkpoint-000250 --output NEW_EVALUATION_OUTPUT
```

For the forward-only fitting diagnostic on an existing checkpoint:

```bash
python -u -m distillation.dpo_probe \
  --run PATH_TO_ORIGINAL_DPO_RUN --output NEW_DIAGNOSTIC_OUTPUT \
  --steps 250 --train-prompts 32 --dev-prompts 32 \
  --pairs-per-prompt 4 --draws 8
```

The probe checks denoising preferences on fixed teacher images, not generated-image reward. See [DPO_PROBE.md](../../docs/DPO_PROBE.md) for interpretation. Commands contain no account, host, scheduler, or login details; run GPU commands within your allocated environment with pinned model caches available.
