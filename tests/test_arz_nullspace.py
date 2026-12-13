import sys
import unittest
from pathlib import Path

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from arz_nullspace import ARZ, operator, project, state, unstate

PAR = ARZ(c0=30., c1=-200., kappa=None, tau=82., rho0=.05, alpha=-.636)
PAR.kappa = PAR.c1 / (PAR.alpha * PAR.rho0)
RNG = np.random.default_rng(0)


def small_mask():
    m = np.ones((7, 6), dtype=bool)
    m[3, 2] = m[0, 5] = False
    return m


def dense_null(A):
    return sla.null_space(A.toarray())


class Model(unittest.TestCase):
    def test_parameters_and_inverse(self):
        p = ARZ(c0=30., c1=-200., kappa=PAR.kappa, tau=82., rho0=.05)
        self.assertAlmostEqual(p.alpha, -.636)
        self.assertEqual(p.check(), [])
        rho, v = np.array([.01, .05, .12]), np.array([28., 20., 2.])
        r2, v2 = p.from_W(*p.to_W(rho, v))
        np.testing.assert_allclose(r2, rho); np.testing.assert_allclose(v2, v)
        l1, l2 = p.lambdas
        self.assertAlmostEqual(l1, p.v0); self.assertAlmostEqual(l2, p.v0 - p.kappa * p.rho0 ** 2)
        self.assertTrue(np.isnan(p.from_W(np.array([-50.]), np.array([0.]))[0][0]))

    def test_stencils_exact_on_linear_fields(self):
        m = small_mask()
        dt, dx = 10., 20.
        t, x = np.meshgrid(np.arange(7) * dt, np.arange(6) * dx, indexing='ij')
        p = ARZ(c0=30., c1=-200., kappa=PAR.kappa, tau=1e12, rho0=.05)
        W1, W2 = .3 * t + .7 * x, -.2 * t + .1 * x
        for stencil in ('central', 'box'):
            L, info = operator(m, dt, dx, p, stencil)
            r = L @ np.concatenate([W1[m], W2[m]])
            l1, l2 = p.lambdas
            M = info['M']
            np.testing.assert_allclose(r[:M], .3 + l1 * .7, atol=1e-9)
            np.testing.assert_allclose(r[M:], -.2 + l2 * .1, atol=1e-9)

    def test_no_row_uses_an_invalid_cell_and_hole_rows_removed(self):
        m = small_mask()
        L, info = operator(m, 10., 20., PAR, 'central')
        self.assertEqual(info['M'], 5 * 4 - 5)
        cnt = sum(m[i, j] and m[i - 1, j] and m[i + 1, j] and m[i, j - 1] and m[i, j + 1]
                  for i in range(1, 6) for j in range(1, 5))
        self.assertEqual(info['M'], cnt)
        _, ib = operator(m, 10., 20., PAR, 'box')
        self.assertEqual(ib['M'], sum(m[i:i + 2, j:j + 2].all() for i in range(6) for j in range(5)))

    def test_projection_matches_dense_svd(self):
        m = small_mask()
        for stencil in ('central', 'box'):
            L, info = operator(m, 10., 20., PAR, stencil)
            A = (10. * L * PAR.s_ref).tocsr()
            Q = dense_null(A)
            y = RNG.normal(size=A.shape[1])
            z, r, d = project(A, y)
            np.testing.assert_allclose(z, Q @ (Q.T @ y), atol=1e-9)
            self.assertTrue(d['accepted'], d)
            self.assertAlmostEqual(d['floor'], d['certificate'], places=10)
            z0 = Q @ RNG.normal(size=Q.shape[1]); mu0 = RNG.normal(size=A.shape[0])
            z2, _, d2 = project(A, z0 + A.T @ mu0)
            np.testing.assert_allclose(z2, z0, atol=1e-8)
            self.assertAlmostEqual(d2['floor'], np.linalg.norm(A.T @ mu0) / np.sqrt(len(z0)), places=8)
            u = Q @ RNG.normal(size=Q.shape[1])
            self.assertAlmostEqual(np.sum((y - u) ** 2), np.sum((y - z) ** 2) + np.sum((z - u) ** 2), places=8)
            np.testing.assert_allclose(project(A, z)[0], z, atol=1e-9)

    def test_no_constraints_and_state_roundtrip(self):
        m = np.zeros((3, 3), dtype=bool); m[1, 1] = True
        L, info = operator(m, 10., 20., PAR, 'central')
        self.assertEqual(info['M'], 0)
        rho, v = np.full((3, 3), .04), np.full((3, 3), 15.)
        y = state(rho, v, m, PAR)
        W = unstate(y, m, PAR)
        np.testing.assert_allclose(W[:, 1, 1], PAR.to_W(np.array(.04), np.array(15.)))
        self.assertTrue(np.isnan(W[0, 0, 0]))


if __name__ == '__main__':
    unittest.main()
