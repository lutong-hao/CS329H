"""CPU mathematical/state-isolation tests; no models, downloads or CUDA."""
import ast
import copy
import hashlib
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

from distillation.clipping_diagnostic import (
    _load_inputs, accumulate_native_replay, build_batch_plan, fingerprint_state, run_clipping_branches,
)
from distillation.config import Config
from distillation.prompt_sampling import PromptSampler


class ClippingDiagnosticTests(unittest.TestCase):
    def optimizer_fixture(self):
        parameter = torch.nn.Parameter(torch.tensor([.4, -.7], dtype=torch.float64))
        optimizer = torch.optim.AdamW([parameter], lr=.03, betas=(.8, .95), eps=1e-8,
                                      weight_decay=0.)
        for grad in ([1., 2.], [-2., .5], [.3, -3.], [2., 1.]):
            optimizer.zero_grad(set_to_none=True)
            parameter.grad = torch.tensor(grad, dtype=parameter.dtype)
            torch.nn.utils.clip_grad_norm_([parameter], 1.)
            optimizer.step()
        parameter.grad = torch.tensor([11., 12.], dtype=parameter.dtype)
        return parameter, copy.deepcopy(optimizer.state_dict())

    def test_help_does_not_import_torch_or_model_packages(self):
        result = subprocess.run([sys.executable, '-S', '-B', '-m',
                                 'distillation.clipping_diagnostic', '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--checkpoint', result.stdout)

    def test_saved_adam_continuation_matches_and_restores_caller(self):
        parameter, saved = self.optimizer_fixture()
        before = parameter.detach().clone()
        previous_grad = parameter.grad.clone()
        source_hash = fingerprint_state(saved)
        raw = torch.tensor([8., -3.], dtype=parameter.dtype)
        expected = torch.nn.Parameter(before.clone())
        direct = torch.optim.AdamW([expected])
        direct.load_state_dict(copy.deepcopy(saved))
        expected.grad = raw.clone()
        expected_norm = float(torch.nn.utils.clip_grad_norm_([expected], 1.))
        direct.step()
        expected_delta = expected.detach() - before

        def measure():
            return {'objective': float(parameter.detach().square().sum())}

        results = run_clipping_branches([parameter], saved, [raw], [1., 5., 10.], measure,
                                        component_gradients={'transport': [raw]})
        actual = results['branches'][0]
        self.assertTrue(results['repeat_check']['passed'])
        self.assertEqual(actual['parameter_sha256'], fingerprint_state([expected.detach()]))
        self.assertEqual(actual['optimizer_sha256'], fingerprint_state(direct.state_dict()))
        self.assertAlmostEqual(actual['grad_norm_before'], expected_norm)
        self.assertAlmostEqual(actual['parameter_update']['l2'], float(expected_delta.norm()))
        self.assertAlmostEqual(actual['parameter_update']['first_order_loss_changes']['transport'],
                               float((raw * expected_delta).sum()))
        self.assertEqual(actual['optimizer_steps'], [5.])
        self.assertTrue(all(branch['optimizer_steps'] == [5.] for branch in results['branches']))
        self.assertEqual(fingerprint_state(saved), source_hash)
        torch.testing.assert_close(parameter.detach(), before, rtol=0, atol=0)
        torch.testing.assert_close(parameter.grad, previous_grad, rtol=0, atol=0)
        fresh_parameter = torch.nn.Parameter(before.clone())
        fresh = torch.optim.AdamW([fresh_parameter], lr=.03, betas=(.8, .95), eps=1e-8, weight_decay=0.)
        fresh_parameter.grad = raw.clone()
        torch.nn.utils.clip_grad_norm_([fresh_parameter], 1.)
        fresh.step()
        self.assertGreater(float((fresh_parameter.detach() - expected.detach()).norm()), 1e-5)

    def test_branch_order_does_not_change_outcomes_or_rng(self):
        parameter, saved = self.optimizer_fixture()
        raw = torch.tensor([8., -3.], dtype=parameter.dtype)
        torch_rng, python_rng = torch.get_rng_state().clone(), random.getstate()
        observations = []

        def measure():
            draw = float(torch.rand(())) + random.random()
            observations.append(draw)
            return {'objective': float(parameter.detach().square().sum()), 'random_fixture': draw}

        first = run_clipping_branches([parameter], saved, [raw], [1., 5., 10.], measure)
        reverse = run_clipping_branches([parameter], saved, [raw], [10., 5., 1.], measure)
        by_threshold = lambda result: {entry['threshold']: entry for entry in result['branches'] if not entry['repeat']}
        for threshold, entry in by_threshold(first).items():
            other = by_threshold(reverse)[threshold]
            self.assertEqual(entry['parameter_sha256'], other['parameter_sha256'])
            self.assertEqual(entry['optimizer_sha256'], other['optimizer_sha256'])
            self.assertEqual(entry['after'], other['after'])
        self.assertTrue(all(draw == observations[0] for draw in observations))
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
        self.assertEqual(random.getstate(), python_rng)

    def test_failure_restores_parameters_gradients_rng_and_source_moments(self):
        parameter, saved = self.optimizer_fixture()
        original, gradient = parameter.detach().clone(), parameter.grad.clone()
        pristine_hash = fingerprint_state(saved)
        rng = torch.get_rng_state().clone()

        def fail_after_update():
            torch.rand(3)
            raise RuntimeError('fixture forward failure')

        with self.assertRaisesRegex(RuntimeError, 'fixture forward'):
            run_clipping_branches([parameter], saved, [torch.ones_like(parameter)], [1.],
                                  fail_after_update, before_metrics={'objective': 1.})
        torch.testing.assert_close(parameter.detach(), original, rtol=0, atol=0)
        torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(fingerprint_state(saved), pristine_hash)

    def test_ragged_plan_matches_production_draws_and_seed_formula(self):
        cfg = Config(accumulation_steps=4, variable_teacher_samples=True, ot_sample_policy='match_teacher',
                     teacher_samples=32, teacher_batch=32, student_batch=32, prompt_sampling='shuffled_epochs')
        prompts = ['a', 'b', 'c', 'd']
        counts = torch.tensor([17, 19, 22, 32])
        bank = {'teacher_features': torch.zeros(4, 32, 3), 'teacher_counts': counts}
        rng = torch.Generator().manual_seed(7).get_state()
        sampler = PromptSampler(4, cfg.seed, cfg.prompt_sampling)
        metadata = sampler.checkpoint_metadata(10, 4)
        plan = build_batch_plan(cfg, prompts, bank, 10, rng, metadata)
        self.assertEqual(len(plan), 4)
        self.assertEqual({item['prompt_id'] for item in plan}, set(range(4)))
        # Extract the real production function without importing GPU/model packages.
        source = Path(__file__).resolve().parents[1] / 'distillation/prepare.py'
        function = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'sample_seed')
        namespace = {'hashlib': hashlib}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
        for micro, item in enumerate(plan):
            pid = sampler.draw(10 * 4 + micro)
            self.assertEqual(item['prompt_id'], pid)
            self.assertEqual(item['student_count'], int(counts[pid]))
            self.assertEqual(item['teacher_indices'], list(range(int(counts[pid]))))
            self.assertEqual(item['student_seeds'], [namespace['sample_seed'](
                cfg.seed, f'training-10-{micro}', pid, j) for j in range(int(counts[pid]))])
        self.assertEqual(plan, build_batch_plan(cfg, prompts, bank, 10, rng, metadata))
        with self.assertRaisesRegex(ValueError, 'sampling state'):
            build_batch_plan(cfg, prompts, bank, 11, rng, metadata)

    def test_native_replay_matches_joint_mean_with_unequal_image_counts(self):
        parameter = torch.nn.Parameter(torch.tensor([[.3, -.2], [.1, .4]], dtype=torch.float32))
        weight = .05
        banks = [(2, .2), (3, -.4), (4, .7), (5, -.1)]

        def sample(seed):
            noise = torch.randn(1, 2, generator=torch.Generator().manual_seed(seed))
            return torch.tanh(noise @ parameter)

        def losses(features, target):
            # A coupled multi-image objective detects accidental per-image losses.
            mean = features.mean(0)
            return {'transport': (mean - target).square().sum() + .2 * mean[0] * mean[1],
                    'preservation': features.square().sum(-1).mean(),
                    'negative_reward': -features[:, 0].mean()}

        direct = 0.
        for micro, (count, target) in enumerate(banks):
            features = torch.cat([sample(100 * micro + j) for j in range(count)])
            terms = losses(features, target)
            direct = direct + (terms['transport'] + weight * terms['preservation']) / 4
        expected = torch.autograd.grad(direct, parameter)[0]
        parameter.grad = None
        totals = {name: torch.zeros_like(parameter, dtype=torch.float64)
                  for name in ('transport', 'preservation', 'negative_reward')}
        for micro, (count, target) in enumerate(banks):
            seeds = [100 * micro + j for j in range(count)]
            first = torch.cat([sample(seed).detach() for seed in seeds]).requires_grad_(True)
            terms = losses(first, target)
            native = torch.autograd.grad(terms['transport'] + weight * terms['preservation'], first,
                                         retain_graph=True)[0]
            cotangents = {name: torch.autograd.grad(value, first, retain_graph=True)[0]
                          for name, value in terms.items()}
            components, replayed = accumulate_native_replay([parameter], sample, seeds, native,
                accumulation_steps=4, component_cotangents=cotangents)
            torch.testing.assert_close(replayed, first.detach(), rtol=0, atol=0)
            for name, values in components.items():
                totals[name].add_(values[0])
        torch.testing.assert_close(parameter.grad, expected, rtol=2e-5, atol=1e-7)
        torch.testing.assert_close(totals['transport'] + weight * totals['preservation'],
                                   parameter.grad.double(), rtol=2e-5, atol=1e-7)

    def test_source_overlap_existing_output_and_external_checkpoint_fail_without_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            checkpoint = source / 'checkpoint-000010'
            checkpoint.mkdir(parents=True)
            existing = root / 'existing'
            existing.mkdir()
            (existing / 'keep.txt').write_text('unchanged')
            for destination in (source / 'diagnostics', root, existing):
                args = SimpleNamespace(source=source, checkpoint=checkpoint, output=destination)
                with self.assertRaises(ValueError):
                    _load_inputs(args)
            with self.assertRaisesRegex(ValueError, 'inside the source'):
                _load_inputs(SimpleNamespace(source=source, checkpoint=root / 'external',
                                             output=root / 'new'))
            self.assertFalse((source / 'diagnostics').exists())
            self.assertFalse((root / 'new').exists())
            self.assertEqual((existing / 'keep.txt').read_text(), 'unchanged')


if __name__ == '__main__':
    unittest.main()
