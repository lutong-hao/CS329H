import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'preference'))
from compare_semantic_heads import correlation_draws, paired_contrasts
from semantic_statistics import weighted_correlation


class PairedHeadComparisonTests(unittest.TestCase):
    def test_same_head_cancels_and_swapping_reverses(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 3)); y = x[:, 0]+rng.normal(size=100)
        ids = np.repeat(np.arange(20), 5)
        point, boot = correlation_draws(x, y, ids, draws=100)
        reference, _ = weighted_correlation(x, y, ids, draws=100)
        np.testing.assert_allclose(point, reference, atol=1e-12)
        points, samples, bands, _ = paired_contrasts([point, point, -point], [boot, boot, -boot], [(0, 1), (0, 2), (2, 0)])
        np.testing.assert_array_equal(points[0], 0)
        np.testing.assert_array_equal(samples[:, 0], 0)
        np.testing.assert_array_equal(bands[0], 0)
        np.testing.assert_allclose(points[1], -points[2])
        np.testing.assert_allclose(samples[:, 1], -samples[:, 2])
        np.testing.assert_allclose(bands[1], -bands[2, :, ::-1])


if __name__ == '__main__':
    unittest.main()
