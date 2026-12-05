import unittest
import torch

from distillation.diagnostic_metrics import diversity, metric_reward_calibration


class DiversityTests(unittest.TestCase):
    def test_distinct_pairs_and_orthogonal_decomposition(self):
        f = torch.tensor([[0., 0.], [2., 0.], [0., 2.]])
        u = torch.tensor([[1.], [0.]])
        value = diversity(f, U=u)
        self.assertAlmostEqual(value['feature_pairwise_squared_l2'], 16 / 3)
        self.assertAlmostEqual(value['projected_pairwise_squared_l2'] +
                               value['complement_pairwise_squared_l2'], 16 / 3)

    def test_pixel_scale_and_collapsed_features(self):
        f = torch.ones(4, 3)
        images = torch.tensor([0., 1., 0., 1.]).reshape(4, 1, 1, 1)
        value = diversity(f, images)
        self.assertAlmostEqual(value['feature_pairwise_squared_l2'], 0)
        self.assertAlmostEqual(value['feature_pairwise_cosine_distance'], 0)
        self.assertAlmostEqual(value['pixel_pairwise_mse'], 4 / 6)
        with self.assertRaises(ValueError):
            diversity(f[:1])


class MetricRewardCalibrationTests(unittest.TestCase):
    def test_linear_reward_matches_unnormalized_quadratic_exactly(self):
        # rank=2 catches accidentally applying the transport objective's /k.
        features = torch.tensor([[0., 0., 0.], [1., 2., 4.], [3., -1., 2.]], dtype=torch.float64)
        U = torch.eye(3, dtype=torch.float64)[:, :2]
        gradient = torch.tensor([2., -1.], dtype=torch.float64)
        Hc = gradient[:, None] @ gradient[None, :]
        values, vectors = torch.linalg.eigh(Hc)
        root = (vectors * values.clamp_min(0).sqrt()) @ vectors.T
        scores = features[:, :2] @ gradient + 7.
        result = metric_reward_calibration(features, scores, U, root,
                                           labels=['teacher/0', 'original/0', 'current/0'])
        self.assertEqual(result['pairs'], 3)
        self.assertAlmostEqual(result['pearson_quadratic_vs_squared_reward'], 1.)
        for row in result['records']:
            i, j = row['left'], row['right']
            self.assertAlmostEqual(row['reward_difference'], float(scores[i] - scores[j]))
            self.assertAlmostEqual(row['quadratic_metric'], float((scores[i] - scores[j]).square()))
            self.assertAlmostEqual(row['quadratic_metric'], row['squared_reward_difference'])
        self.assertEqual(result['records'][1]['right_label'], 'current/0')

    def test_metric_cannot_predict_sign_and_exposes_blind_direction(self):
        features = torch.tensor([[0., 0.], [0., 2.], [1., 0.]])
        U = torch.tensor([[1.], [0.]])
        root = torch.ones(1, 1)
        scores = features[:, 1]
        positive = metric_reward_calibration(features, scores, U, root)
        negative = metric_reward_calibration(features, -scores, U, root)
        for first, second in zip(positive['records'], negative['records']):
            self.assertEqual(first['quadratic_metric'], second['quadratic_metric'])
            self.assertEqual(first['squared_reward_difference'], second['squared_reward_difference'])
            self.assertEqual(first['reward_difference'], -second['reward_difference'])
        blind = positive['records'][0]
        self.assertEqual(blind['quadratic_metric'], 0.)
        self.assertEqual(blind['squared_reward_difference'], 4.)
        self.assertAlmostEqual(positive['pearson_quadratic_vs_squared_reward'], -.5)

    def test_root_factor_orientation_and_offset_invariance(self):
        # A nonsymmetric factor catches accidentally evaluating root.T @ root.
        features = torch.tensor([[1., 0.], [0., 0.], [0., 2.]])
        root = torch.tensor([[2., 3.], [0., 1.]])
        scores = torch.tensor([1., 0., 4.])
        result = metric_reward_calibration(features, scores, torch.eye(2), root)
        shifted = metric_reward_calibration(features + 9., scores + 20., torch.eye(2), root)
        self.assertEqual(result['records'], shifted['records'])
        self.assertEqual(result['records'][0]['quadratic_metric'], 13.)

    def test_finite_large_values_do_not_overflow_mean_or_correlation(self):
        features = torch.tensor([[0.], [1e154], [1e154]], dtype=torch.float64)
        result = metric_reward_calibration(features, features[:, 0], torch.ones(1, 1), torch.ones(1, 1))
        self.assertAlmostEqual(result['pearson_quadratic_vs_squared_reward'], 1.)
        self.assertTrue(torch.isfinite(torch.tensor(result['mean_quadratic_metric'], dtype=torch.float64)))
        self.assertAlmostEqual(result['mean_quadratic_metric'] / 1e308, 2 / 3)

    def test_undefined_correlation_and_invalid_inputs(self):
        features = torch.tensor([[0., 0.], [1., 0.], [2., 0.]])
        U, root = torch.eye(2), torch.eye(2)
        self.assertIsNone(metric_reward_calibration(features, torch.ones(3), U, root)['pearson_quadratic_vs_squared_reward'])
        self.assertIsNone(metric_reward_calibration(features, torch.arange(3.), U, torch.zeros_like(root))['pearson_quadratic_vs_squared_reward'])
        self.assertIsNone(metric_reward_calibration(features[:2], torch.arange(2.), U, root)['pearson_quadratic_vs_squared_reward'])
        with self.assertRaisesRegex(ValueError, 'one scalar reward'):
            metric_reward_calibration(features, torch.ones(2), U, root)
        with self.assertRaisesRegex(ValueError, 'rank, rank'):
            metric_reward_calibration(features, torch.ones(3), U, torch.ones(1, 1))
        with self.assertRaisesRegex(ValueError, 'finite'):
            metric_reward_calibration(features, torch.tensor([0., float('nan'), 1.]), U, root)
        with self.assertRaisesRegex(ValueError, 'one string'):
            metric_reward_calibration(features, torch.ones(3), U, root, labels=['teacher'])


if __name__ == '__main__':
    unittest.main()
