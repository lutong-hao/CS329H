"""CPU-only coverage reporting against the saved sampling policy and log scope."""
import json
from pathlib import Path
import tempfile
import unittest

from cluster.diagnose_training import diagnose


class TrainingCoverageTests(unittest.TestCase):
    def summary(self, prompt_lists, *, policy='shuffled_epochs', population=10,
                accumulation=2, steps=None, omit_policy=False, omit_config=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            steps = steps or list(range(1, len(prompt_lists) + 1))
            for step, ids in zip(steps, prompt_lists):
                row = dict(step=step, loss=1., transport=.5, preservation=.5, grad_norm=2.,
                           pickscore_gain=0., projected_drift_squared=.1)
                if ids is not None:
                    row['prompt_ids'] = ids
                rows.append(row)
            (root / 'train.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            config = dict(preservation_weight=1., max_grad_norm=1.)
            if accumulation is not None:
                config['accumulation_steps'] = accumulation
            if not omit_policy:
                config['prompt_sampling'] = policy
            if not omit_config:
                (root / 'train-config.json').write_text(json.dumps(config))
            (root / 'geometry-report.json').write_text(json.dumps(dict(
                train_comparisons=population, rank=2, feature_dimension=4)))
            return diagnose(root, window=1)[0]

    def test_shuffled_prefix_before_and_after_first_epoch(self):
        short = self.summary([[9, 4], [0, 3], [1, 6]])['prompt_sampling']
        self.assertEqual(short['policy'], 'shuffled_epochs')
        self.assertTrue(short['complete_policy_prefix'])
        self.assertEqual(short['expected_unique_under_shuffled_epochs'], 6)
        self.assertEqual(short['expected_unique_under_configured_policy'], 6)
        self.assertIsNone(short['expected_unique_under_uniform_sampling'])
        self.assertTrue(short['coverage_matches_shuffled_prefix_expectation'])
        longer = self.summary([[9, 4], [0, 3], [1, 6], [2, 5], [8, 7], [6, 9]])['prompt_sampling']
        self.assertEqual(longer['actual_draws'], 12)
        self.assertEqual(longer['expected_unique_under_shuffled_epochs'], 10)
        self.assertEqual(longer['actual_unique'], 10)

    def test_partial_or_gapped_logs_never_claim_shuffled_expected_coverage(self):
        for options in (
            dict(prompt_lists=[[0, 1], [2, 3]], steps=[2, 3]),
            dict(prompt_lists=[[0, 1], [2, 3]], steps=[1, 3]),
            dict(prompt_lists=[[0, 1], None, [2, 3]]),
            dict(prompt_lists=[[0, 1], [2]], accumulation=2),
            dict(prompt_lists=[[0, 1], [2, 3]], accumulation=None),
            dict(prompt_lists=[[0, 1], [2, 3]], population=None),
            dict(prompt_lists=[[0, 1], [2, 10]], population=10),
        ):
            with self.subTest(options=options):
                result = self.summary(**options)['prompt_sampling']
                self.assertFalse(result['complete_policy_prefix'])
                self.assertIsNone(result['expected_unique_under_shuffled_epochs'])
                self.assertIsNone(result['expected_unique_under_uniform_sampling'])
                self.assertIsNone(result['expected_unique_under_configured_policy'])
                self.assertIsNone(result['coverage_matches_shuffled_prefix_expectation'])
                self.assertIn('unavailable', result['expectation'])

    def test_replacement_expectation_remains_conditional_and_legacy_compatible(self):
        expected = 10 * (1 - .9**4)
        for omit_policy in (False, True):
            with self.subTest(omit_policy=omit_policy):
                result = self.summary([[0, 0], [0, 1]], policy='with_replacement', omit_policy=omit_policy)['prompt_sampling']
                self.assertEqual(result['policy'], 'with_replacement')
                self.assertEqual(result['policy_source'], 'legacy_default' if omit_policy else 'configuration')
                self.assertAlmostEqual(result['expected_unique_under_uniform_sampling'], expected)
                self.assertIsNone(result['expected_unique_under_shuffled_epochs'])
                self.assertEqual(result['actual_unique'], 2)
                self.assertIn('not the actual coverage', result['expectation'])
        partial = self.summary([[0, 1], None], policy='with_replacement')['prompt_sampling']
        self.assertAlmostEqual(partial['expected_unique_under_uniform_sampling'], 10 * (1 - .9**2))
        self.assertFalse(partial['complete_prompt_history'])
        self.assertIn('observed draws only', partial['expectation'])

    def test_duplicate_prompt_ids_are_reported_as_policy_contradiction(self):
        result = self.summary([[0, 0], [1, 2]])
        coverage = result['prompt_sampling']
        self.assertEqual(coverage['expected_unique_under_shuffled_epochs'], 4)
        self.assertEqual(coverage['actual_unique'], 3)
        self.assertFalse(coverage['coverage_matches_shuffled_prefix_expectation'])
        self.assertTrue(any('contradicts' in item for item in result['limitations']))

    def test_missing_or_unknown_policy_does_not_infer_replacement(self):
        for options in (dict(policy='not-a-policy'), dict(omit_config=True)):
            with self.subTest(options=options):
                result = self.summary([[0, 1], [2, 3]], **options)['prompt_sampling']
                self.assertIsNone(result['expected_unique_under_configured_policy'])
                self.assertIsNone(result['expected_unique_under_uniform_sampling'])
                self.assertFalse(result['complete_policy_prefix'])
                self.assertIn('unavailable or unsupported', result['expectation'])

    def test_single_prompt_population_and_empty_id_lists(self):
        one = self.summary([[0], [0]], population=1, accumulation=1)['prompt_sampling']
        self.assertEqual(one['expected_unique_under_shuffled_epochs'], 1)
        empty = self.summary([[]], population=1, accumulation=1)['prompt_sampling']
        self.assertEqual(empty['actual_draws'], 0)
        self.assertFalse(empty['complete_policy_prefix'])
        self.assertIsNone(empty['expected_unique_under_shuffled_epochs'])


if __name__ == '__main__':
    unittest.main()
