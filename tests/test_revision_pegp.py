import sys
import unittest
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from revision_pegp import JointPEGP
from revision_cases import score, load_case
from calibration import calibrate_pressure

class KernelCheck(unittest.TestCase):
    def setUp(self):
        self.x=torch.tensor([[1.,2.],[.3,1.],[2.,4.]],dtype=torch.double)
        self.y=torch.tensor([[20.,13.],[40.,12.],[50.,10.]],dtype=torch.double)

    def test_operator_against_independent_derivatives(self):
        for method in ('arz','lwr'):
            m=JointPEGP(method,self.x,self.y,1.,3.,.02)
            x,y=self.x[0],self.x[1]
            def base(x,y):
                return (2*m.log_amplitude-.5*((x-y)/m.log_lengths.exp()).square().sum()).exp()
            k=base(x,y)
            dx=torch.autograd.functional.jacobian(lambda z:base(z,y),x)
            dy=torch.autograd.functional.jacobian(lambda z:base(x,z),y)
            def grad_at(z):
                return torch.autograd.functional.jacobian(lambda a:base(a,z),x,create_graph=True)
            mixed=torch.autograd.functional.jacobian(grad_at,y)
            r,v=m.reference
            vel=[v/3,(v-.02*r*r)/3] if method=='arz' else [m.log_wave[0].exp()/3,-m.log_wave[1].exp()/3]
            directions=[torch.stack([v.new_ones(()),c]) for c in vel]
            a=-m.alpha_logit.sigmoid()/m.log_tau.exp() if method=='arz' else None
            b=(1-m.alpha_logit.sigmoid())/m.log_tau.exp() if method=='arz' else None
            for i in range(2):
                for j in range(2):
                    if method=='arz':
                        B=[-a,b]
                        expected=(directions[i]@mixed@directions[j])*(i==j)+B[i]*(directions[i]@dx)+B[j]*(directions[j]@dy)+(a*a+b*b)*k
                    else:
                        expected=sum(d@mixed@d*w for d,w in zip(directions,[m.weight_logit.sigmoid(),1-m.weight_logit.sigmoid()]))*[1,m.slope][i]*[1,m.slope][j]
                    p,res=m.kernel(x[None],torch.tensor([i]),y[None],torch.tensor([j]))
                    torch.testing.assert_close(p.squeeze()*m.scale[i]*m.scale[j],expected)
                    if i!=j: self.assertEqual(res.item(),0.)
            z,ids,_=m.inducing()
            K=sum(m.kernel(z,ids,z,ids))
            torch.testing.assert_close(K,K.T)
            self.assertGreaterEqual(torch.linalg.eigvalsh(K).min().item(),-1e-10)
            _,cov,_=m.moments(self.x,m.inducing())
            torch.testing.assert_close(cov,torch.stack([K[2*i:2*i+2,2*i:2*i+2] for i in range(len(self.x))]))

    def test_kernel_variance_budget_on_different_grids(self):
        for method in ('arz', 'lwr'):
            for dx in (.1, 100.):
                m = JointPEGP(method, self.x, self.y, 5., dx, .02)
                initial = m.kernel_scales()
                for key in ('physics_variance_by_target', 'residual_variance_by_target'):
                    self.assertAlmostEqual(np.mean(initial[key]), .5)
                with torch.no_grad():
                    m.log_total_variance.fill_(np.log(3.))
                    m.physics_logit.fill_(np.log(4.))
                    m.log_lengths[1].add_(1.)
                    if method == 'lwr':
                        m.residual_split_logit.fill_(-2.)
                fitted = m.kernel_scales()
                self.assertAlmostEqual(np.mean(fitted['physics_variance_by_target']), 2.4)
                self.assertAlmostEqual(np.mean(fitted['residual_variance_by_target']), .6)
                if method == 'arz':
                    physical = torch.tensor(fitted['residual_variance_by_target'], dtype=m.scale.dtype) * m.scale.square()
                    torch.testing.assert_close(physical[0], physical[1])

    def test_highd_datasets(self):
        coords, truth, obs, heldout, dt, dx = load_case('highd_20m10s', '10')
        self.assertEqual(truth.shape, (118, 20, 2))
        self.assertEqual((dt, dx), (10., 20.))
        np.testing.assert_allclose(np.nanmean(obs, axis=(0, 1)), [42.65, 11.52], atol=.02)
        seen = np.isfinite(obs)
        np.testing.assert_allclose(obs[seen], truth[seen])
        self.assertEqual(int(np.isfinite(obs[..., 0]).sum()), 1004)
        base = Path(__file__).resolve().parents[1] / 'data' / 'highd_edie_20m10s'
        flow = np.load(base / 'full_flow.npy')
        ok = np.isfinite(truth[..., 1])
        np.testing.assert_allclose(flow[ok], truth[..., 0][ok] * truth[..., 1][ok] * 3.6, rtol=1e-12)
        for seed in range(1, 5):
            cells = [np.isfinite(load_case('highd_20m10s', f'{r}s{seed}')[2][..., 0]) for r in (10, 20, 30, 40, 50)]
            self.assertTrue(all(np.all(a <= b) for a, b in zip(cells, cells[1:])))
            self.assertFalse(np.array_equal(cells[0], seen[..., 0]))
        with self.assertRaises(ValueError):
            load_case('highd_20m10s', '10x')

    def test_pressure_calibration_subcharacteristic(self):
        _, _, obs, *_ = load_case('highd_20m10s', '10')
        pairs = obs[np.isfinite(obs[..., 0])]
        kappa = calibrate_pressure(pairs)
        (rho0, v0), (slope, _) = pairs.mean(0), np.polyfit(pairs[:, 1], pairs[:, 0], 1)
        c_slow, c_eq = v0 - kappa * rho0**2, v0 + rho0 / slope
        self.assertAlmostEqual(c_slow, c_eq)
        self.assertLess(c_eq, v0)

    def test_mask_and_reference(self):
        _,truth,obs,heldout,*_=load_case('highd_20m10s','10')
        pred=truth.copy()
        pred[~heldout]=np.nan
        self.assertEqual(score(truth,pred,heldout)['density']['rmse'],0)
        _,truth,obs,heldout,*_=load_case('pems','4')
        self.assertEqual(heldout.any(axis=0).sum(),4)
        np.testing.assert_allclose(obs[np.isfinite(obs)],truth[np.isfinite(obs)])

    def test_nontrivial_variational_posterior_and_observation_noise(self):
        m = JointPEGP('arz', self.x, self.y, 1., 3., .02)
        with torch.no_grad():
            m.q_mean.copy_(torch.linspace(-.2, .4, 6))
            m.q_raw[2, 0] = .6
            m.q_raw[0, 0] = -.3
        query = self.x[:2] + .1
        z, ids, L = m.inducing()
        xx = query.repeat_interleave(2, 0)
        tasks = ids[:4]
        K = sum(m.kernel(xx, tasks, xx, tasks))
        cross = sum(m.kernel(xx, tasks, z, ids))
        qL = m.q_raw.tril(-1) + m.q_raw.diag().exp().diag()
        A = torch.linalg.solve_triangular(L, cross.T, upper=False)
        full = K + A.T @ (qL @ qL.T - torch.eye(6)) @ A
        mu, cov, parts = m.moments(query, (z, ids, L))
        torch.testing.assert_close(sum(parts), (A.T @ m.q_mean).reshape(2, 2))
        torch.testing.assert_close(cov, torch.stack([full[:2, :2], full[2:, 2:]]))
        fields, latent, noisy = m.physical(mu, cov)
        for i, rho in enumerate(fields[:, 0]):
            inv = 1 / (.02 * rho.detach())
            J = torch.tensor([[inv, -inv], [0., 1.]], dtype=self.x.dtype)
            B = J @ m.scale.diag()
            torch.testing.assert_close(latent[i], B @ cov[i] @ B.T)
            torch.testing.assert_close(noisy[i], B @ (cov[i] + m.log_noise_var.exp().diag()) @ B.T)

if __name__=='__main__':
    unittest.main()
