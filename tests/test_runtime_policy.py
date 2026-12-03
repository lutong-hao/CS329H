"""Saved-policy and execution-boundary checks without CUDA or model downloads."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from distillation.config import Config, fingerprint, protocol, write_json
from distillation.integrity import verify_numerics_receipt
from distillation.numerics import numerics_settings, run_with_numerics


class RuntimePolicyTests(unittest.TestCase):
    def test_legacy_protocol_identity_and_strict_opt_in(self):
        cfg = Config()
        old = cfg.to_dict()
        old.pop('strict_numerics')
        legacy = Config(**old)
        self.assertFalse(legacy.strict_numerics)
        self.assertEqual(protocol(cfg, ['prompt']), protocol(legacy, ['prompt']))
        self.assertNotIn('strict_numerics', protocol(cfg, ['prompt']))
        strict = protocol(replace(cfg, strict_numerics=True), ['prompt'])
        self.assertEqual(strict['numerical_policy_version'], 1)
        self.assertNotEqual(fingerprint(strict), fingerprint(protocol(cfg, ['prompt'])))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            write_json(path, old)
            self.assertFalse(Config.load(path).strict_numerics)
            write_json(path, dict(old, strict_numerics='true'))
            with self.assertRaisesRegex(ValueError, 'strict_numerics'):
                Config.load(path)

    def test_policy_covers_forward_backward_and_receipt_checks(self):
        before = numerics_settings()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(output=tmp, strict_numerics=True, precision='fp32')
            def operation():
                self.assertEqual(numerics_settings()['sdpa_backends'],
                                 dict(math=True, flash=False, efficient=False, cudnn=False))
                parameter = torch.tensor(3., requires_grad=True)
                parameter.register_hook(lambda grad: self.assertTrue(
                    torch.are_deterministic_algorithms_enabled()) or grad)
                parameter.square().backward()
                return float(parameter.grad)
            self.assertEqual(run_with_numerics(cfg, 'geometry', operation), 6.)
            self.assertTrue(verify_numerics_receipt(tmp, 'geometry', cfg))
            record = json.loads((Path(tmp) / 'numerics-geometry.json').read_text())
            self.assertEqual(record['policy']['policy_version'], 1)
            record['effective_at_exit']['cuda_matmul_allow_tf32'] = True
            write_json(Path(tmp) / 'numerics-geometry.json', record)
            with self.assertRaisesRegex(ValueError, 'inconsistent effective'):
                verify_numerics_receipt(tmp, 'geometry', cfg)
        self.assertEqual(numerics_settings(), before)

    def test_failed_stage_restores_policy_and_does_not_approve_receipt(self):
        before = numerics_settings()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(output=tmp, strict_numerics=True, precision='fp32')
            def failure():
                raise RuntimeError('simulated failure')
            with self.assertRaisesRegex(RuntimeError, 'simulated failure'):
                run_with_numerics(cfg, 'geometry', failure)
            with self.assertRaisesRegex(ValueError, 'differs from'):
                verify_numerics_receipt(tmp, 'geometry', cfg)
            legacy = replace(cfg, strict_numerics=False)
            run_with_numerics(legacy, 'legacy', lambda: None)
            self.assertFalse((Path(tmp) / 'numerics-legacy.json').exists())
        self.assertEqual(numerics_settings(), before)

    def test_diagnostics_inherit_saved_policy_before_gpu_work(self):
        from distillation import probe, controlled_diagnostic
        before = numerics_settings()
        with tempfile.TemporaryDirectory() as tmp:
            write_json(Path(tmp) / 'train-config.json', Config(strict_numerics=True).to_dict())
            def runner(args, policy):
                self.assertTrue(policy['enabled'])
                self.assertEqual(numerics_settings()['float32_matmul_precision'], 'highest')
                return 'entered'
            with patch.object(probe, '_run', side_effect=runner):
                self.assertEqual(probe.run(argparse.Namespace(output=tmp)), 'entered')
            with patch.object(controlled_diagnostic, '_run', side_effect=runner):
                self.assertEqual(controlled_diagnostic.run(argparse.Namespace(source=tmp)), 'entered')
        self.assertEqual(numerics_settings(), before)

    def test_direct_gpu_stage_wrappers_preserve_policy_through_body(self):
        from distillation import comparisons, prepare, train, experiment
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(output=tmp, strict_numerics=True, precision='fp32')
            def body(*args, **kwargs):
                self.assertFalse(numerics_settings()['cuda_matmul_allow_tf32'])
                self.assertTrue(numerics_settings()['deterministic_algorithms'])
                return 19
            for module, public, internal, args in (
                    (comparisons, 'build_geometry', '_build_geometry', (cfg,)),
                    (prepare, 'cache_teacher', '_cache_teacher', (cfg, ['prompt'])),
                    (prepare, 'cache_original', '_cache_original', (cfg, ['prompt'])),
                    (prepare, 'estimate_geometry', '_estimate_geometry', (cfg, ['prompt'])),
                    (train, 'train', '_train', (cfg, ['prompt'])),
                    (experiment, 'evaluate', '_evaluate', (cfg, 2))):
                with self.subTest(stage=public), patch.object(module, internal, side_effect=body):
                    self.assertEqual(getattr(module, public)(*args), 19)

    def test_execution_cap_keeps_full_config_and_resumes_from_checkpoint(self):
        from distillation import experiment, train
        cfg = Config(updates=1250)
        self.assertEqual(train.training_stop_step(cfg, 20), 20)
        self.assertEqual(train.training_stop_step(cfg), 1250)
        for cap in (0, -1, 1251, True):
            with self.assertRaises(ValueError):
                train.training_stop_step(cfg, cap)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.output, cfg.prompts = tmp, str(root / 'prompts.jsonl')
            Path(cfg.prompts).write_text('{"prompt":"test"}\n')
            checkpoint = root / 'checkpoint-000020'
            checkpoint.mkdir()
            torch.save({'step': 20}, checkpoint / 'training-state.pt')
            (root / 'latest-checkpoint.txt').write_text(str(checkpoint))
            with patch.object(train, 'train') as worker:
                experiment.train_stage(cfg, stop_after_updates=20)
                worker.assert_not_called()
                experiment.train_stage(cfg)
                worker.assert_called_once_with(cfg, ['test'], resume=str(checkpoint))
            (root / 'latest-checkpoint.txt').unlink()
            with patch.object(train, 'train') as worker:
                experiment.train_stage(cfg, stop_after_updates=20)
                worker.assert_called_once_with(cfg, ['test'], resume=None, stop_after_updates=20)
            self.assertEqual(cfg.updates, 1250)


if __name__ == '__main__':
    unittest.main()
