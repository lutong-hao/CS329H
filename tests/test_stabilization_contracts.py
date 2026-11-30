from pathlib import Path
import json

import numpy as np
import pytest
import torch

from distillation.config import Config
from distillation.diagnostic_suite import plan
from distillation.final_test import require_disjoint
from distillation.transport import Transport


def test_presets_are_explicit_matched_factors():
    configs = [Config.load(path).to_dict() for path in sorted(Path('distillation/configs').glob('controlled-*.json'))]
    assert len(configs) == 6
    assert {(c['student_batch'], c['preservation_weight']) for c in configs} == {
        (n, w) for n in (2, 4) for w in (0, .001, .01)}
    for c in configs:
        assert c['teacher_samples'] == c['teacher_batch'] == 4
        assert c['geometry_anchors'] == 'balanced'
        assert c['learning_rate'] == 1e-5 and c['max_grad_norm'] == 1
        c.pop('student_batch'); c.pop('preservation_weight')
    assert all(c == configs[0] for c in configs)


def test_suite_reuses_exact_initialization_and_never_changes_sources():
    commands = plan(Path('/source'), Path('/output'))
    assert len(commands) == 16
    assert '--initialization' not in commands[0]
    for command in commands[1:]:
        assert command[command.index('--initialization') + 1] == '/output/selective-s2-p0/initialization.pt'
    assert all(command[command.index('--source') + 1] == '/source' for command in commands)
    assert len({command[command.index('--output') + 1] for command in commands}) == len(commands)


def test_final_test_excludes_training_and_development():
    development = [dict(prompt='Train prompt', image_sha256=['a']), dict(prompt='Validation prompt', image_sha256=['b'])]
    require_disjoint([dict(prompt='Untouched test', image_sha256=['c'])], development)
    for row in [dict(prompt=' VALIDATION  prompt ', image_sha256=['c']),
                dict(prompt='Test', image_sha256=['a'])]:
        with pytest.raises(ValueError, match='overlaps'):
            require_disjoint([row], development)


def test_global_and_mixed_costs_match_explicit_psd_transforms():
    torch.manual_seed(17)
    x, y = torch.randn(1, 4, 3, dtype=torch.double), torch.randn(1, 4, 3, dtype=torch.double)
    h = torch.diag(torch.tensor([1., 2., 4.], dtype=torch.double))
    local = torch.diag(torch.tensor([3., 1., .5], dtype=torch.double))
    geometry = {'U': torch.eye(3, dtype=torch.double), 'root': local.sqrt()[None], 'global_Hc': h}
    ids = torch.tensor([0])
    for metric, weight in [('global', 0.), ('mixture', .4)]:
        expected_root = (weight * local + (1 - weight) * h).sqrt()
        expected = Transport(.1)(x, y, {**geometry, 'root': expected_root[None]}, ids)
        actual = Transport(.1, metric, weight)(x, y, geometry, ids)
        torch.testing.assert_close(actual, expected)
