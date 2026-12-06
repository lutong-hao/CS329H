"""Verify the reported training diagnostics using archived observations only."""
from pathlib import Path
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'evidence/diagnostics'
read = lambda name: json.loads((DATA / name).read_text())
early = read('early_training_audit.json')
assert early['clipped_updates'] == 962 and early['updates'] == 1000
ratios = [p['weighted_preservation_to_transport_ratio'] for p in early['probes']
          if p['phase'] == 'checkpoint']
assert len(ratios) == 4 and round(min(ratios), 2) == 0.88 and round(max(ratios), 2) == 6.49
raw = read('matched_vjp_records.json')['examples']
assert len(raw) == 8 and len({r['prompt_id'] for r in raw}) == 4
summary = read('matched_vjp_summary.json')
for key in ['full_to_tail_parameter_norm_ratio', 'full_tail_parameter_cosine']:
    values = [r[key] for r in raw]
    np.testing.assert_allclose(np.median(values), summary[key]['median'], atol=1e-12)
for r in raw:
    assert max(r[h]['forward_feature_max_error'] for h in ['2', '10']) <= 1e-6
assert round(summary['full_to_tail_parameter_norm_ratio']['median'], 2) == 45.27
assert round(summary['full_tail_parameter_cosine']['median'], 3) == 0.057
print('Verified clipping, four component-gradient ratios, and eight matched full/tail derivatives.')
