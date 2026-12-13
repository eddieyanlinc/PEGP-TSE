import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from revision_cases import load_case, loop_columns


class NgsimCases(unittest.TestCase):
    def test_probe_case(self):
        coords, truth, obs, test, dt, dx = load_case('ngsim_20m10s', '10s3')
        self.assertEqual((dt, dx), (10., 20.))
        self.assertEqual(truth.shape, (262, 30, 2))
        seen = np.isfinite(obs[..., 0])
        self.assertTrue(np.array_equal(test, ~seen))
        np.testing.assert_allclose(obs[seen], truth[seen])

    def test_loop4(self):
        coords, truth, obs, test, dt, dx = load_case('ngsim_20m10s', 'loop4')
        cols = loop_columns(dx, truth.shape[1])
        self.assertEqual(cols, [3, 9, 15, 21])
        seen = np.isfinite(obs[..., 0])
        self.assertTrue(seen[:, cols].all())
        self.assertEqual(seen.sum(), truth.shape[0] * 4)
        self.assertTrue(np.array_equal(test, ~seen))
        np.testing.assert_allclose(obs[:, cols], truth[:, cols])


if __name__ == '__main__':
    unittest.main()
