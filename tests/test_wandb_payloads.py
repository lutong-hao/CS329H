import json
from pathlib import Path
import tempfile
import unittest

from distillation.wandb_payloads import collect_payload


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'run'
        self.root.mkdir()

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) + '\n')

    def rows(self, values):
        (self.root / 'train.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in values))

    def test_ot_history_clipping_and_config_privacy(self):
        self.write('train-config.json', {
            'learning_rate': 1e-5, 'max_grad_norm': 1.0, 'preservation_weight': .01,
            'precision': 'fp32', 'activation_checkpointing': True,
            'student_model': 'stable-diffusion-v1-5/stable-diffusion-v1-5',
            'pickscore_model': '/private/SECRET', 'teacher_model': 'SECRET/private-model',
            'output': '/home/SECRET', 'prompts': '/home/SECRET/prompts',
            'teacher_revision': 'SECRET', 'prompt_sampling': 'SECRET',
            'rank': 'SECRET', 'seed': [1, 2], 'strict_numerics': 'true',
            'comparison_manifest_sha256': 'SECRET', 'username': 'SECRET',
        })
        self.rows([
            {'step': 1, 'loss': 1.1, 'transport': 1., 'preservation': 10., 'grad_norm': .5,
             'prompt_ids': [7654], 'prompt': 'SECRET', 'student_seeds': [1, 2],
             'arbitrary': 'SECRET', 'new_metric': 123},
            {'step': 2, 'loss': 1., 'transport': .8, 'preservation': 20., 'grad_norm': 2.,
             'scaled_grad_norm': 30000, 'step_seconds': 4., 'student_diversity_squared': 3.5},
        ])
        self.write('amp-retries.jsonl', {'step': 2, 'loss': 100., 'grad_norm': 100000.})
        payload = collect_payload(self.root)
        self.assertNotIn('SECRET', json.dumps(payload))
        self.assertNotIn('prompt_ids', json.dumps(payload))
        self.assertEqual(payload['config']['method'], 'ot')
        self.assertNotIn('strict_numerics', payload['config'])
        self.assertNotIn('seed', payload['config'])
        self.assertEqual(payload['history'][0]['metrics']['train/weighted_preservation'], .1)
        self.assertFalse(payload['history'][0]['metrics']['train/clipped'])
        self.assertTrue(payload['history'][1]['metrics']['train/clipped'])
        self.assertEqual(payload['summary']['train/clipped_fraction'], .5)
        self.assertEqual(payload['history'][1]['metrics']['train/grad_norm'], 2.)
        self.assertNotIn('train/scaled_grad_norm', payload['history'][1]['metrics'])
        self.assertEqual(payload['history'][1]['metrics']['train/student_diversity_squared'], 3.5)

    def test_complete_valid_last_duplicate_wins_and_partial_is_skipped(self):
        self.write('resolved-config.json', {'max_grad_norm': 1.})
        self.rows([
            {'step': 2, 'loss': 2.}, {'step': 1, 'loss': 1.},
            {'step': 2, 'loss': .2}, {'step': 2, 'loss': float('nan')},
            {'step': 2, 'loss': .1, 'grad_norm': float('inf')},
            {'step': True, 'loss': .1}, {'step': 0, 'loss': .1},
            {'step': 3, 'grad_norm': .1}, {'step': 4, 'loss': '1.0'},
        ])
        with (self.root / 'train.jsonl').open('a') as stream:
            stream.write('broken\n{"step":2,"loss":0.0}')
        payload = collect_payload(self.root)
        self.assertEqual([r['step'] for r in payload['history']], [1, 2])
        self.assertEqual(payload['history'][1]['metrics']['train/loss'], .2)
        self.assertTrue(payload['warnings'])
        json.dumps(payload, allow_nan=False)

    def test_dpo_matching_evaluation_and_paired_comparison(self):
        self.write('dpo-config.json', {'schema_version': 3, 'config': {'precision': 'fp32', 'max_grad_norm': 1},
                                    'beta': 5000, 'preference_source': 'pickscore',
                                    'pairing_policy': 'bank_cover', 'source_run': 'SECRET'})
        self.rows([{'step': 1, 'loss': .693, 'implicit_accuracy': .5, 'logit': 0., 'grad_norm': 12.,
                    'transport': 456, 'prompt_ids': [100], 'timesteps': [0, 400], 'pair_counts': [16]}])
        self.write('evaluation-report.json', {'metrics': {'pickscore_gain': {'mean': 999.}}})
        self.write('matched-evaluation/evaluation-report.json', {
            'heldout_prompts': 500, 'samples_per_prompt': 4,
            'metrics': {'pickscore_gain': {'mean': .0187, 'ci95': [-.05, .09]},
                        'pickscore_win_fraction': {'mean': .48, 'ci95': [.38, .58]},
                        'preservation_squared': {'mean': 20.44},
                        'adapted_diversity_squared': {'mean': 2.1}, 'SECRET': {'mean': 42}},
            'checkpoint': '/SECRET', 'limitations': 'SECRET'})
        self.write('matched-evaluation/matched-comparison.json', {
            'prompts': 500, 'identical_prompt_ids_and_sample_seeds': True,
            'original_scores_within_tolerance': True, 'original_score_max_abs_difference': 0.,
            'adapted_pickscore_difference_current_minus_source': {'mean': -.0095, 'ci95': [-.06, .04]},
            'per_prompt_differences': [999], 'interpretation': 'SECRET'})
        payload = collect_payload(self.root)
        self.assertEqual(payload['config']['method'], 'diffusion_dpo')
        self.assertEqual(payload['config']['beta'], 5000)
        self.assertEqual(payload['history'][0]['metrics']['train/dpo/loss'], .693)
        self.assertNotIn('train/transport', payload['history'][0]['metrics'])
        self.assertNotIn('train/loss', payload['history'][0]['metrics'])
        self.assertEqual(payload['summary']['eval/pickscore_gain/mean'], .0187)
        self.assertEqual(payload['summary']['eval/pickscore_gain/ci95_low'], -.05)
        self.assertEqual(payload['summary']['eval/paired/adapted_pickscore_difference_current_minus_source/mean'], -.0095)
        self.assertNotIn('SECRET', json.dumps(payload))
        self.assertNotIn('per_prompt_differences', json.dumps(payload))

    def test_known_geometry_diagnostics_and_probe_aggregate_without_identifiers(self):
        self.write('geometry-report.json', {'rank': 64, 'trace_H': 1.4, 'retained_energy': .83,
                                           'heldout_retained_energy': .76, 'source_counts': {'SECRET': 100},
                                           'train_pickscore_preference_accuracy': None, 'eigenvalues': [1, 2]})
        self.write('diagnostics/training-diagnostics.json', {'schema_version': 1,
            'prompt_sampling': {'actual_unique': 436, 'actual_coverage_fraction': .872, 'ids': ['SECRET']},
            'scalar_loss_scales': {'weighted_preservation_to_transport_ratio': 1.09},
            'amp_retries': {'events': 2, 'distinct_step_labels': [121]}, 'output': 'SECRET'})
        self.write('diagnostics/probe-SECRET/report.json', {'schema_version': 2, 'checkpoint_step': 100,
            'configuration': {'precision': 'fp32', 'activation_checkpointing': True},
            'records': [{'phase': 'checkpoint', 'prompt_id': 987, 'prompt': 'SECRET',
                         'parameter_gradients': {'transport_norm': 2., 'raw_preservation_norm': 20.,
                                                'transport_preservation_cosine': -.4, 'note': 'SECRET'}},
                        {'phase': 'checkpoint', 'parameter_gradients': {'transport_norm': 4.}},
                        {'phase': 'SECRET', 'parameter_gradients': {'transport_norm': 999.}}]})
        payload = collect_payload(self.root)
        self.assertEqual(payload['summary']['geometry/rank'], 64)
        self.assertEqual(payload['summary']['diagnostics/prompt_sampling/actual_unique'], 436)
        key = 'probe/checkpoint_100/fp32/checkpointing_on/checkpoint/transport_norm/'
        self.assertEqual(payload['summary'][key + 'mean'], 3.)
        self.assertEqual(payload['summary'][key + 'observations'], 2)
        self.assertNotIn('SECRET', json.dumps(payload))
        self.assertNotIn('eigenvalues', json.dumps(payload))

    def test_missing_and_sparse_roots_are_safe_to_follow(self):
        missing = collect_payload(self.root / 'future')
        self.assertEqual(missing['config'], {'method': 'unknown'})
        self.assertEqual(missing['history'], [])
        self.assertEqual(missing['summary'], {})
        self.assertTrue(missing['warnings'])
        empty = collect_payload(self.root)
        self.assertEqual(empty['summary'], {})
        self.write('status.json', {'status': 'running', 'error': 'SECRET'})
        self.assertNotIn('SECRET', json.dumps(collect_payload(self.root)))

    def test_symlink_outside_run_is_not_read(self):
        outside = Path(self.tmp.name) / 'outside.json'
        outside.write_text(json.dumps({'learning_rate': 999.}))
        (self.root / 'resolved-config.json').symlink_to(outside)
        payload = collect_payload(self.root)
        self.assertNotIn('learning_rate', payload['config'])
        self.assertTrue(payload['warnings'])

    def test_config_precedence_and_strict_scalar_types(self):
        self.write('resolved-config.json', {'learning_rate': 1e-4, 'max_grad_norm': 1.})
        self.write('train-config.json', {'learning_rate': 1e-5, 'max_grad_norm': True,
                                        'rank': float('inf'), 'precision': 'fp32', 'strict_numerics': True})
        self.rows([{'step': 1, 'loss': 1., 'grad_norm': 3.}])
        payload = collect_payload(self.root)
        self.assertEqual(payload['config']['learning_rate'], 1e-5)
        self.assertNotIn('max_grad_norm', payload['config'])
        self.assertNotIn('rank', payload['config'])
        self.assertNotIn('train/clipped', payload['history'][0]['metrics'])

    def test_nonfinite_report_fields_and_bad_intervals_are_omitted(self):
        self.write('evaluation-report.json', {'metrics': {
            'pickscore_gain': {'mean': float('nan'), 'ci95': [float('-inf'), 1.]},
            'preservation_squared': {'mean': 2., 'ci95': [3., 1.]}}})
        self.write('geometry-report.json', {'rank': 10**1000})
        payload = collect_payload(self.root)
        self.assertEqual(payload['summary'], {'eval/preservation_squared/mean': 2.})
        json.dumps(payload, allow_nan=False)

    def test_unknown_report_schema_and_malformed_config_are_ignored(self):
        self.write('diagnostics/training-diagnostics.json', {'schema_version': 999,
                   'amp_retries': {'events': 99}})
        self.write('diagnostics/probe-x/report.json', {'schema_version': 999, 'checkpoint_step': 10,
                   'records': [{'phase': 'checkpoint', 'parameter_gradients': {'transport_norm': 100}}]})
        (self.root / 'train-config.json').write_text('{')
        payload = collect_payload(self.root)
        self.assertEqual(payload['summary'], {})
        self.assertTrue(payload['warnings'])


if __name__ == '__main__':
    unittest.main()
