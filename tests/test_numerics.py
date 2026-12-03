"""Backend-policy checks without CUDA, model files, or network access."""
import os
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from distillation.numerics import numerics_settings, strict_numerics


class StrictNumericsTests(unittest.TestCase):
    def test_requests_math_sdpa_and_full_precision_without_initializing_cuda(self):
        before = numerics_settings()
        with patch('torch.cuda.is_initialized', return_value=False):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
                with strict_numerics() as report:
                    settings = numerics_settings()
                    self.assertFalse(settings['cuda_initialized'])
                    self.assertEqual(settings['float32_matmul_precision'], 'highest')
                    for name in ('cuda_matmul_allow_tf32', 'cudnn_allow_tf32', 'cudnn_benchmark'):
                        self.assertFalse(settings[name])
                    for name in ('cudnn_deterministic', 'deterministic_algorithms', 'deterministic_warn_only'):
                        self.assertTrue(settings[name])
                    self.assertEqual(settings['sdpa_backends'], {
                        'math': True, 'flash': False, 'efficient': False, 'cudnn': False})
                    self.assertEqual(settings['cublas_workspace_config'], ':4096:8')
                    self.assertEqual(report['effective'], settings)
                    self.assertIn('warn_only=True', ' '.join(report['limitations']))
                self.assertNotIn('CUBLAS_WORKSPACE_CONFIG', os.environ)
        self.assertEqual(numerics_settings(), before)

    def test_restores_medium_precision_and_custom_backend_selection(self):
        before = numerics_settings()
        try:
            torch.set_float32_matmul_precision('medium')
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.deterministic = False
            torch.use_deterministic_algorithms(False, warn_only=True)
            with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]):
                with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':16:8'}):
                    snapshot = numerics_settings()
                    with strict_numerics() as report:
                        self.assertEqual(report['effective']['cublas_workspace_config'], ':16:8')
                    self.assertEqual(numerics_settings(), snapshot)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = before['cuda_matmul_allow_tf32']
            torch.set_float32_matmul_precision(before['float32_matmul_precision'])
            torch.backends.cudnn.benchmark = before['cudnn_benchmark']
            torch.backends.cudnn.allow_tf32 = before['cudnn_allow_tf32']
            torch.backends.cudnn.deterministic = before['cudnn_deterministic']
            torch.use_deterministic_algorithms(before['deterministic_algorithms'],
                warn_only=before['deterministic_warn_only'])
        self.assertEqual(numerics_settings(), before)

    def test_restores_flags_and_replaced_environment_after_exception(self):
        with patch('torch.cuda.is_initialized', return_value=False):
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': 'previous-value'}):
                before = numerics_settings()
                with self.assertRaisesRegex(RuntimeError, 'diagnostic failure'):
                    with strict_numerics():
                        self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
                        raise RuntimeError('diagnostic failure')
                self.assertEqual(numerics_settings(), before)

    def test_existing_cuda_context_does_not_claim_workspace_was_configured(self):
        with patch('torch.cuda.is_initialized', return_value=True):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
                before = numerics_settings()
                with strict_numerics() as report:
                    self.assertNotIn('CUBLAS_WORKSPACE_CONFIG', os.environ)
                    self.assertEqual(report['cublas_workspace_policy'], 'unchanged_cuda_already_initialized')
                    self.assertIn('unverified', ' '.join(report['limitations']))
                self.assertEqual(numerics_settings(), before)

    def test_disabled_context_leaves_all_settings_unchanged(self):
        before = numerics_settings()
        with strict_numerics(enabled=False) as report:
            self.assertFalse(report['enabled'])
            self.assertEqual(report['effective'], before)
            self.assertEqual(numerics_settings(), before)
        self.assertEqual(numerics_settings(), before)


if __name__ == '__main__':
    unittest.main()
