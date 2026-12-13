import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from mitra_edie import crossing, domain_totals, integrate, pieces, switch_counts

TE, XE = np.array([0., 5., 10.]), np.array([0., 10., 20., 30.])


def traj(t, x, lane, vid=1, v=None):
    t = np.asarray(t, float)
    return dict(id=np.full(len(t), vid), t=t, x=np.asarray(x, float), lane=np.asarray(lane),
                v=np.zeros(len(t)) if v is None else np.asarray(v, float))


def cat(*trs):
    return {k: np.concatenate([tr[k] for tr in trs]) for k in trs[0]}


class Edie(unittest.TestCase):
    def test_constant_speed_crosses_both_edges(self):
        t = np.arange(0, 10 + 1e-9, 1 / 3)
        seg, _ = pieces(traj(t, 2 + 2 * t, np.full(len(t), 4), v=np.full(len(t), 2.)), 4)
        T, D, V, n = integrate(seg, TE, XE)
        np.testing.assert_allclose(T, [[4, 1, 0], [0, 4, 1]], atol=1e-12)
        np.testing.assert_allclose(D, 2 * T, atol=1e-12)
        np.testing.assert_allclose(V[T > 0] / T[T > 0], 2.)
        np.testing.assert_array_equal(n, [[1, 1, 0], [0, 1, 1]])
        np.testing.assert_allclose(domain_totals(seg, TE, XE), (10., 20.))

    def test_stationary_vehicle_and_domain_clipping(self):
        t = np.arange(-2, 12 + 1e-9, .5)
        seg, _ = pieces(traj(t, np.full(len(t), 15.), np.full(len(t), 4)), 4)
        T, D, _, n = integrate(seg, TE, XE)
        np.testing.assert_allclose(T, [[0, 5, 0], [0, 5, 0]], atol=1e-12)
        np.testing.assert_allclose(D, 0)
        np.testing.assert_allclose(domain_totals(seg, TE, XE), (10., 0.))

    def test_lane_switch_at_time_midpoint(self):
        seg, sw = pieces(traj([0, 1, 2], [0, 2, 4], [4, 5, 5]), 4)
        T, D, _, _ = integrate(seg, TE, XE)
        self.assertAlmostEqual(T.sum(), .5); self.assertAlmostEqual(D.sum(), 1.)
        np.testing.assert_allclose(np.r_[sw['out']].ravel(), [.5, 1.])
        self.assertEqual(switch_counts(sw['out'], TE, XE).sum(), 1)
        self.assertEqual(len(sw['into'][0]), 0)
        seg5, sw5 = pieces(traj([0, 1, 2], [0, 2, 4], [4, 5, 5]), 5)
        T5, _, _, _ = integrate(seg5, TE, XE)
        self.assertAlmostEqual(T5.sum(), 1.5)
        self.assertEqual(switch_counts(sw5['into'], TE, XE).sum(), 1)

    def test_vehicles_do_not_mix_and_count_once(self):
        a = traj(np.arange(0, 4.01, .5), np.full(9, 5.), np.full(9, 4), vid=1)
        b = traj(np.arange(0, 4.01, .5), np.full(9, 5.), np.full(9, 4), vid=2)
        T, _, _, n = integrate(pieces(cat(a, b), 4)[0], TE, XE)
        self.assertAlmostEqual(T[0, 0], 8.); self.assertEqual(n[0, 0], 2)

    def test_backward_step(self):
        t, x = np.array([0., 1, 2, 3]), np.array([1., 3, 2.5, 6])
        seg, _ = pieces(traj(t, x, [4] * 4), 4)
        _, D, _, _ = integrate(seg, TE, XE)
        self.assertAlmostEqual(D.sum(), 5.)

    def test_crossing_more_than_one_edge_is_rejected(self):
        with self.assertRaises(ValueError):
            crossing(np.array([0.]), np.array([25.]), np.array([0.]), np.array([1.]), 0., 10., 3)


if __name__ == '__main__':
    unittest.main()
