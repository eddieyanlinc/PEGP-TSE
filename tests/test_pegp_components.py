import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from pegp_components import shares, similarity
from revision_pegp import JointPEGP


class SharesCheck(unittest.TestCase):
    def test_identities(self):
        rng = np.random.default_rng(0)
        phys, res = rng.normal(size=(50, 2)), rng.normal(size=(50, 2))
        out = shares(phys + res, phys, res, ('a', 'b'))
        for k in ('a', 'b', 'joint'):
            self.assertAlmostEqual(out[k]['S_phys'] + out[k]['S_res'], 1.)
        self.assertAlmostEqual(out['joint']['ratio_res_phys'], out['joint']['S_res'] / out['joint']['S_phys'])

    def test_joint_is_unit_free(self):
        rng = np.random.default_rng(1)
        phys, res = rng.normal(size=(50, 2)), rng.normal(size=(50, 2))
        a = shares(phys + res, phys, res, ('a', 'b'))
        s = np.array([1., 1000.])
        b = shares((phys + res) * s, phys * s, res * s, ('a', 'b'))
        for k in ('a', 'b'):
            self.assertAlmostEqual(a[k]['S_phys'], b[k]['S_phys'])


class SimilarityCheck(unittest.TestCase):
    def test_self_and_scale(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 6))
        K = X @ X.T
        out = similarity(K, 3.7 * K, rank=5)
        self.assertAlmostEqual(out['cka'], 1., places=10)
        self.assertLess(out['max_deg'], 1e-4)

    def test_cka_matches_feature_formula(self):
        rng = np.random.default_rng(2)
        X, Y = rng.normal(size=(30, 4)), rng.normal(size=(30, 3))
        Xc, Yc = X - X.mean(0), Y - Y.mean(0)
        expected = np.linalg.norm(Xc.T @ Yc) ** 2 / (np.linalg.norm(Xc.T @ Xc) * np.linalg.norm(Yc.T @ Yc))
        self.assertAlmostEqual(similarity(X @ X.T, Y @ Y.T, rank=3)['cka'], expected, places=10)

    def test_orthogonal_subspaces(self):
        X = np.zeros((10, 2)); X[0, 0], X[1, 0], X[2, 1], X[3, 1] = 1, -1, 1, -1
        Y = np.zeros((10, 2)); Y[4, 0], Y[5, 0], Y[6, 1], Y[7, 1] = 1, -1, 1, -1
        out = similarity(X @ X.T, Y @ Y.T, rank=2)
        self.assertAlmostEqual(out['min_deg'], 90., places=6)
        self.assertAlmostEqual(out['cka'], 0., places=12)


class DecompositionCheck(unittest.TestCase):
    def test_mean_is_sum_of_parts_and_grams_add_up(self):
        torch.manual_seed(0)
        sites = torch.rand(12, 2, dtype=torch.double) * 10
        y = torch.stack([20 + 30 * torch.rand(12, dtype=torch.double), 25 - 10 * torch.rand(12, dtype=torch.double)], -1)
        for method in ('arz', 'lwr'):
            m = JointPEGP(method, sites, y, 10., 20., .01)
            with torch.no_grad():
                m.q_mean.normal_()
                f = m.inducing()
                x = torch.rand(7, 2, dtype=torch.double) * 10
                mean, _, (p, r) = m.moments(x, f)
                self.assertLess(float((mean - p - r).abs().max()), 1e-12)
                tasks = torch.tensor([0] * 7 + [1] * 7)
                xx = torch.cat([x, x])
                Kp, Kr = m.kernel(xx, tasks, xx, tasks)
                self.assertTrue(torch.allclose(Kp, Kp.T) and torch.allclose(Kr, Kr.T))
                self.assertLess(float(Kr[:7, 7:].abs().max()), 1e-15)


if __name__ == '__main__':
    unittest.main()
