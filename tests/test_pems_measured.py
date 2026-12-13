import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from pems_measured import station_fields, MPH

NEW = ROOT / 'data' / 'pems'


class Processing(unittest.TestCase):
    def test_station_fields(self):
        h = pd.DataFrame({'q0': [161.], 'v0': [66.7], 'q1': [145.], 'v1': [61.4],
                          'q2': [98.], 'v2': [52.], 'q3': [89.], 'v3': [47.1]})
        q, v, k = station_fields(h, range(4))
        self.assertAlmostEqual(v[0] / MPH, 58.68, places=2)
        self.assertAlmostEqual(q[0], 12 * 493 / 4)
        self.assertAlmostEqual(k[0], q[0] / (3.6 * v[0]))
        _, _, k_slow = station_fields(pd.DataFrame({'q0': [10.], 'v0': [2.]}), [0])
        self.assertAlmostEqual(k_slow[0], 120 / (3.6 * 5 * MPH))


@unittest.skipUnless(NEW.exists(), 'run tools/pems_measured.py first')
class Loader(unittest.TestCase):
    def test_masks(self):
        from revision_cases import load_case
        for case in ('4', '7', '9', '4s3', '7s1'):
            coords, truth, obs, test, dt, dx = load_case('pems', case)
            seen = np.isfinite(obs[..., 0])
            miss = int(case.split('s')[0])
            self.assertEqual((dt, truth.shape), (300, (288, 11, 2)))
            self.assertFalse((test & seen).any())
            self.assertTrue(np.isfinite(truth[test]).all())
            self.assertTrue(seen[:, [0, -1]].any(0).all())
            self.assertEqual(int((~seen.any(0)).sum()), miss)
            np.testing.assert_allclose(obs[seen], truth[seen])

    def test_coordinates(self):
        from revision_cases import load_case, station_grid
        coords, *_, dt, dx = load_case('pems', '4')
        np.testing.assert_allclose(coords[0, :, 1] * dx, np.load(NEW / 'space_m.npy'))
        np.testing.assert_allclose(coords[:, 0, 0] * dt, np.load(NEW / 'time_s.npy'))
        self.assertEqual((coords[..., 1].min(), coords[..., 1].max()), (0, 10))
        self.assertTrue(station_grid(coords))
        self.assertFalse(station_grid(load_case('highd_20m10s', '10')[0]))

    def test_sweep_cases(self):
        from revision_cases import sweep_cases
        self.assertEqual(sweep_cases('pems', 4), ['4', '4s1', '4s2', '4s3', '4s4'])
        self.assertEqual(sweep_cases('pems', 7), ['7', '7s1', '7s2', '7s3', '7s4'])
        self.assertEqual(sweep_cases('pems', 9), ['9'])
        self.assertEqual(sweep_cases('highd_20m10s', 8), ['8', '8s1', '8s2', '8s3', '8s4'])

    def test_no_imputed_station_kept(self):
        screen = pd.read_csv(NEW / 'checks' / 'station_screening.csv')
        kept = screen[screen['kept']]
        self.assertTrue((kept['pct_observed_mean'] >= 74).all())
        self.assertEqual(set(np.load(NEW / 'station_ids.npy').tolist()), set(kept['station']))


if __name__ == '__main__':
    unittest.main()
