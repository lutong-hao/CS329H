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
    _load_inputs, accumulate_native_replay, build_batch_plan, fingerprint_state, localized_replay,
    parser, run, run_clipping_branches,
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

    def test_localization_preserves_native_ragged_mean_and_measures_chain_gain(self):
        parameter = torch.nn.Parameter(torch.tensor([[.3, -.2], [.1, .4]], dtype=torch.float32))
        weight = .05

        def sample(seed, trace=None):
            noise = torch.randn(1, 2, generator=torch.Generator().manual_seed(seed))
            if trace is not None:
                noise.requires_grad_(True)
                trace.record('denoise/input', noise)
            feature = torch.tanh(noise @ parameter)
            if trace is not None:
                trace.record('pickscore/features', feature)
            return feature

        def terms(x, target):
            mean = x.mean(0)
            return dict(transport=(mean - target).square().sum() + .2 * mean[0] * mean[1],
                        preservation=x.square().sum(-1).mean(), negative_reward=-x[:, 0].mean())

        banks = [(2, .2), (3, -.4), (4, .7), (5, -.1)]
        direct = 0.
        for micro, (count, target) in enumerate(banks):
            losses = terms(torch.cat([sample(micro * 100 + j) for j in range(count)]), target)
            direct = direct + (losses['transport'] + weight * losses['preservation']) / 4
        expected = torch.autograd.grad(direct, parameter)[0]
        parameter.grad = None
        for micro, (count, target) in enumerate(banks):
            seeds = [micro * 100 + j for j in range(count)]
            leaf = torch.cat([sample(seed).detach() for seed in seeds]).requires_grad_(True)
            losses = terms(leaf, target)
            native = torch.autograd.grad(losses['transport'] + weight * losses['preservation'], leaf, retain_graph=True)[0]
            cotangents = {name: torch.autograd.grad(loss, leaf, retain_graph=True)[0] for name, loss in losses.items()}
            _, replayed, evidence, _ = localized_replay([parameter], sample, sample, seeds, native,
                cotangents, accumulation_steps=4, names=['layer.lora_A.weight'], preservation_weight=weight)
            self.assertEqual(evidence['checks_status'], 'within_tolerance')
            torch.testing.assert_close(replayed, leaf.detach(), rtol=0, atol=0)
            self.assertAlmostEqual(evidence['feature_cotangent_norms']['preservation']['l2'],
                                   float((cotangents['preservation'] / 4).double().norm()))
            module = evidence['lora_modules']['layer']
            for energy in module['fraction_of_parameter_gradient_squared_norm'].values():
                self.assertAlmostEqual(energy, 1.)
            self.assertEqual(len(evidence['stages']), count * 2)
            for stage in evidence['stages']:
                self.assertAlmostEqual(stage['value_rms'], stage['value_l2'] / 2 ** .5)
                self.assertAlmostEqual(stage['gradients']['weighted_preservation']['l2'],
                                       weight * stage['gradients']['preservation']['l2'])
        torch.testing.assert_close(parameter.grad, expected, rtol=2e-5, atol=1e-7)

    def test_update_scales_use_baseline_rng_and_preserve_independent_adam_branch(self):
        parameter, saved = self.optimizer_fixture()
        before = parameter.detach().clone()
        raw = 2 * before
        gradients = {'combined': [raw], 'negative_reward': [torch.tensor([-1., 0.], dtype=parameter.dtype)]}
        rng = torch.get_rng_state().clone()

        def measure():
            return {'objective': float(parameter.detach().square().sum()),
                    'pickscore': float(parameter.detach()[0]), 'random_fixture': float(torch.rand(()))}

        ordinary = run_clipping_branches([parameter], saved, [raw], [1., 5.], measure,
                                         component_gradients=gradients)
        checked = run_clipping_branches([parameter], saved, [raw], [1., 5.], measure,
            component_gradients=gradients, update_scales=[1., .1, .01])
        self.assertEqual([b['parameter_sha256'] for b in ordinary['branches']],
                         [b['parameter_sha256'] for b in checked['branches']])
        self.assertEqual([b['optimizer_sha256'] for b in ordinary['branches']],
                         [b['optimizer_sha256'] for b in checked['branches']])
        self.assertTrue(checked['repeat_check']['passed'])
        branch = checked['branches'][0]
        records = branch['update_scale_check']['records']
        self.assertEqual(len(records), 3)
        for record in records:
            self.assertEqual(record['metrics']['random_fixture'], branch['before']['random_fixture'])
            self.assertAlmostEqual(record['first_order_loss_changes']['pickscore'],
                -record['scale'] * branch['parameter_update']['first_order_loss_changes']['negative_reward'])
        self.assertLess(abs(records[-1]['linearization_residuals']['objective']),
                        abs(records[0]['linearization_residuals']['objective']) / 100)
        torch.testing.assert_close(parameter.detach(), before, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_opt_in_combinations_fail_before_reading_or_creating_outputs(self):
        base = ['--source', '/missing/source', '--checkpoint', '/missing/checkpoint', '--output', '/missing/output']
        defaults = parser().parse_args(base)
        self.assertFalse(defaults.localize_gradients)
        self.assertIsNone(defaults.update_scales)
        self.assertIsNone(defaults.finite_difference_eps)
        self.assertEqual(defaults.thresholds, [1., 5., 10.])
        for options, message in [(['--localize-gradients', '--skip-component-gradients'], 'require component'),
                                 (['--suffix-gradient-steps', '1', '2'], 'require --localize'),
                                 (['--update-scales', '.1', '--thresholds', '5'], 'include clipping threshold 1')]:
            with self.assertRaisesRegex(ValueError, message):
                run(parser().parse_args(base + options))

    def test_scale_forward_failure_restores_all_caller_state(self):
        parameter, saved = self.optimizer_fixture()
        before, old_grad = parameter.detach().clone(), parameter.grad.clone()
        pristine = fingerprint_state(saved)
        rng = torch.get_rng_state().clone()
        calls = 0

        def measure():
            nonlocal calls
            calls += 1
            torch.rand(2)
            if calls == 3:  # Baseline, post-Adam, then first scaled forward.
                raise RuntimeError('scaled forward fixture failed')
            return {'objective': float(parameter.detach().square().sum())}

        raw = 2 * before
        with self.assertRaisesRegex(RuntimeError, 'scaled forward fixture'):
            run_clipping_branches([parameter], saved, [raw], [1.], measure,
                component_gradients={'combined': [raw]}, update_scales=[1., .1])
        torch.testing.assert_close(parameter.detach(), before, rtol=0, atol=0)
        torch.testing.assert_close(parameter.grad, old_grad, rtol=0, atol=0)
        self.assertEqual(fingerprint_state(saved), pristine)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))


if __name__ == '__main__':
    unittest.main()
