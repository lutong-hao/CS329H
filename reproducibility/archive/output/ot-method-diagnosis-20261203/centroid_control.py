"""Relaxed metric-coordinate controls on actual OT250 saved evaluations.

These moves are not generated images, pooled-feature reconstructions, or LoRA
updates. They measure objective geometry and cannot predict new PickScores.
"""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np
import torch
from geomloss import SamplesLoss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'training-investigation-20261203'))
from investigate import read_rows, recover

torch.set_num_threads(2)
source = HERE.parent / 'gpu-diagnostics-20261203/code/results/dpo-final-2026-12-03/reference-ot-250-a6000/evaluation.jsonl.gz'
solver = SamplesLoss('sinkhorn', p=2, blur=math.sqrt(.05), scaling=.8,
                     debias=True, backend='tensorized')
records = []
for row in read_rows(source):
    q, ids, _, _ = recover(row)
    x, y, z = q[ids['original']], q[ids['teacher']], q[ids['current']]
    shift = y.mean(0) - x.mean(0)
    mean_term = float(.5 * shift.square().sum())
    original, actual = float(solver(x, y)), float(solver(z, y))
    budget = float((z-x).norm())
    alpha = min(1., budget / max(float(shift.norm()) * math.sqrt(len(x)), 1e-30))
    controls = []
    for label, fraction in [('centroid_10pct', .1), ('same_metric_displacement_budget', alpha), ('centroid_full', 1.)]:
        moved = x + fraction * shift
        value = float(solver(moved, y))
        predicted = original - (2*fraction-fraction*fraction)*mean_term
        controls.append(dict(control=label, fraction=fraction, transport=value,
                             transport_improvement=original-value,
                             translation_identity_error=value-predicted,
                             displacement_l2=float((moved-x).norm())))
    records.append(dict(prompt_id=row['prompt_id'], original_transport=original,
                        actual_transport=actual, actual_improvement=original-actual,
                        actual_metric_displacement_l2=budget, controls=controls))
summary = {}
for label in ['centroid_10pct', 'same_metric_displacement_budget', 'centroid_full']:
    selected = [next(c for c in r['controls'] if c['control']==label) for r in records]
    summary[label] = dict(mean_transport=np.mean([c['transport'] for c in selected]),
                         mean_improvement=np.mean([c['transport_improvement'] for c in selected]),
                         fraction_better_than_actual=np.mean([c['transport'] < r['actual_transport'] for c, r in zip(selected,records)]),
                         max_translation_identity_error=max(abs(c['translation_identity_error']) for c in selected))
result = dict(scope=__doc__, source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              prompts=len(records), original_mean_transport=np.mean([r['original_transport'] for r in records]),
              actual_mean_transport=np.mean([r['actual_transport'] for r in records]), controls=summary,
              limitation='An abstract metric-coordinate move with the same displacement budget does not establish attainability by a shared LoRA, preservation in pooled space, or reward gain.', records=records)
(HERE/'centroid-control.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='records'}, indent=2))
