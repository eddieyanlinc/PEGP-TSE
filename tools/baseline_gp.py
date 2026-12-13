import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import gpytorch
from linear_operator.operators import DenseLinearOperator
from torch.utils.data import DataLoader, TensorDataset

from revision_cases import load_case, score, station_grid
from calibration import calibrate_pressure
from training_utils import Plateau, prefer_blocking_sync

torch.set_default_dtype(torch.float64)
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'baselines'
GPROT_CONVERGE = dict(window=200, tol=.005, min_steps=1600, max_steps=16000)
PRGP_CONVERGE = dict(window=50, tol=.005, min_steps=500, max_steps=5000)


def affine_fd(obs):
    rho, v = obs.T
    slope, jam = np.polyfit(v, rho, 1)
    return -jam / slope, jam


class DirectionalKernel(gpytorch.kernels.Kernel):
    def __init__(self, variance=.2, lengthscale=(150., 13.), theta=.18, **kw):
        super().__init__(**kw)
        self.register_parameter('raw_variance', torch.nn.Parameter(torch.tensor(variance)))
        self.register_constraint('raw_variance', gpytorch.constraints.Positive())
        self.register_parameter('raw_theta', torch.nn.Parameter(torch.tensor(theta)))
        self.register_constraint('raw_theta', gpytorch.constraints.Interval(0., 2 * math.pi))
        self.register_parameter('raw_ls', torch.nn.Parameter(torch.tensor(lengthscale)))
        self.register_constraint('raw_ls', gpytorch.constraints.Positive())

    def _scaled(self, X):
        th = self.raw_theta_constraint.transform(self.raw_theta)
        c, s = torch.cos(th), torch.sin(th)
        R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
        return (X @ R.t()) / self.raw_ls_constraint.transform(self.raw_ls)

    def forward(self, x1, x2, diag=False, **params):
        var = self.raw_variance_constraint.transform(self.raw_variance)
        if diag:
            return var.expand(x1.size(0))
        a, b = self._scaled(x1), self._scaled(x2)
        r2 = ((a**2).sum(1, keepdim=True) - 2 * a @ b.t() + (b**2).sum(1, keepdim=True).t()).clamp_min(0.)
        r = torch.sqrt(r2.clamp_min(1e-36)) * math.sqrt(5.)
        return DenseLinearOperator(var * (1 + r + r**2 / 3) * torch.exp(-r))


class SVGP(gpytorch.models.ApproximateGP):
    def __init__(self, z, kernel, mean):
        q = gpytorch.variational.CholeskyVariationalDistribution(z.size(0))
        super().__init__(gpytorch.variational.VariationalStrategy(self, z, q, learn_inducing_locations=True))
        self.mean_module, self.covar_module = mean, kernel

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def predict(model, lik, x, chunk=4096):
    model.eval(); lik.eval()
    with torch.no_grad():
        dists = [lik(model(c)) for c in x.split(chunk)]
        return torch.cat([d.mean for d in dists]).cpu().numpy()


def gp_rotated(coords, obs, dt, dx, device, seed=0, iters=1600, converge=False):
    seen = np.isfinite(obs[..., 0])
    X = np.stack([coords[..., 1] * dx / 4., coords[..., 0] * dt / 5.], -1).reshape(-1, 2)
    Xtr = X[seen.ravel()]
    pred = np.empty(obs.shape)
    info = {}
    for i, name in enumerate(('density', 'speed')):
        np.random.seed(seed); torch.manual_seed(seed)
        y = obs[..., i][seen]
        m, s = y.mean(), y.std()
        M = int(np.clip(int(seen.sum() * .02), 100, 500))
        z = Xtr[np.random.permutation(len(Xtr))[:M]]
        t = lambda a: torch.as_tensor(a, device=device)
        model = SVGP(t(z), DirectionalKernel(), gpytorch.means.ConstantMean()).to(device)
        lik = gpytorch.likelihoods.GaussianLikelihood()
        lik.noise = torch.tensor(.1)
        lik = lik.to(device)
        model.train(); lik.train()
        opt = torch.optim.Adam(list(model.parameters()) + list(lik.parameters()), lr=.1)
        mll = gpytorch.mlls.VariationalELBO(lik, model, num_data=len(y))
        xt, yt = t(Xtr), t((y - m) / s)
        stop = Plateau(**GPROT_CONVERGE) if converge else None
        it = 0
        while True:
            opt.zero_grad()
            loss = -mll(model(xt), yt)
            loss.backward()
            opt.step()
            if it % 400 == 0:
                print(f'gprot {name} it {it} elbo {-loss.item():.4f}', flush=True)
            it += 1
            if stop.update(loss.item()) if stop else it >= iters:
                break
        pred[..., i] = (predict(model, lik, t(X)) * s + m).reshape(obs.shape[:2])
        k = model.covar_module
        info[name] = dict(theta=float(k.raw_theta_constraint.transform(k.raw_theta)),
                          lengthscale=k.raw_ls_constraint.transform(k.raw_ls).tolist(), inducing=M, iterations=it)
        if stop:
            info[name]['training'] = stop.summary()
            print(f'gprot {name} stopped at it {it}, converged {stop.converged()}', flush=True)
    return pred, info


def se_svgp(z):
    return SVGP(z, gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=2)), gpytorch.means.ZeroMean())


def prgp(method, coords, obs, dt, dx, device, seed=42, epochs=500, M=300, lr=1e-3, batch=1024, gamma=1., pseudo=10,
         converge=False):
    torch.manual_seed(seed); np.random.seed(seed)
    nt, nx = obs.shape[:2]
    T, X = (nt - 1) * dt, (nx - 1) * dx
    seen = np.isfinite(obs[..., 0])
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)
    Z_all = t(np.stack([coords[..., 0] / (nt - 1), coords[..., 1] / (nx - 1)], -1).reshape(-1, 2))
    xtr = Z_all[t(seen.ravel()).bool()]
    rho_o, v_o = obs[seen].T
    q_o = rho_o * v_o
    mR, sR, mV, sV = rho_o.mean(), rho_o.std(), v_o.mean(), v_o.std()
    mQ, sQ = q_o.mean(), q_o.std()
    yv, yr, yq = t((v_o - mV) / sV), t((rho_o - mR) / sR), t((q_o - mQ) / sQ)
    v_free, rho_jam = affine_fd(obs[seen])
    N = len(xtr)
    continuous = station_grid(coords)

    fields = {'lwr': ['v', 'r', 'q'], 'arz': ['v', 'r']}[method]
    models = {f: se_svgp(xtr[torch.randperm(N, device=device)[:M]].clone()).to(device) for f in fields}
    liks = {f: gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(1e-4)).to(device) for f in fields}
    mlls = {f: gpytorch.mlls.VariationalELBO(liks[f], models[f], num_data=N) for f in fields}
    n_res = 2 if method == 'arz' else 1
    shadows = [gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel()).to(device) for _ in range(n_res)]
    extra = []
    if method == 'lwr':
        pass
    else:
        kappa = calibrate_pressure(obs[seen])
        tau_raw = torch.nn.Parameter(t(math.log((20 - 1) / (120 - 20)))); extra = [tau_raw]
    params = [p for f in fields for p in list(models[f].parameters()) + list(liks[f].parameters())]
    opt = torch.optim.Adam(params + [p for k in shadows for p in k.parameters()] + extra, lr=lr)
    model_params = [p for f in fields for p in models[f].parameters()]
    loader = DataLoader(TensorDataset(xtr, yv, yr, yq), batch_size=batch, shuffle=True)

    def sample(f, z):
        d = models[f](z)
        return d.mean + d.stddev * torch.randn_like(d.mean)

    def d(u, z):
        g = torch.autograd.grad(u, z, torch.ones_like(u), create_graph=True)[0]
        return g[:, 0] / T, g[:, 1] / X

    def shadow_nll(k, g, z):
        C = k(z).to_dense() + 1e-4 * torch.eye(len(z), device=device)
        return -gpytorch.distributions.MultivariateNormal(torch.zeros_like(g), C).log_prob(g)

    stop = Plateau(**PRGP_CONVERGE) if converge else None
    e = 0
    while True:
        for f in fields:
            models[f].train(); liks[f].train()
        total = 0.
        for xb, vb, rb, qb in loader:
            opt.zero_grad()
            batch_y = dict(v=vb, r=rb, q=qb)
            loss = -sum(mlls[f](models[f](xb), batch_y[f]) for f in fields)
            z = (torch.rand(pseudo, 2, dtype=Z_all.dtype, device=device) if continuous else
                 Z_all[torch.randint(len(Z_all), (pseudo,), device=device)].clone()).requires_grad_(True)
            if method == 'lwr':
                r = mR + sR * sample('r', z)
                q = mQ + sQ * sample('q', z)
                r_t, _ = d(r, z)
                _, q_x = d(q, z)
                phys = shadow_nll(shadows[0], (r_t + q_x) * dt / sR, z)
            else:
                v = mV + sV * sample('v', z)
                r = mR + sR * sample('r', z)
                r_t, _ = d(r, z)
                _, q_x = d(r * v, z)
                w = v + kappa * r**2 / 2
                w_t, w_x = d(w, z)
                tau = 1 + 119 * torch.sigmoid(tau_raw)
                V = v_free * (1 - r / rho_jam)
                g1 = (r_t + q_x) * dt / sR
                g2 = (w_t + v * w_x - (V - v) / tau) * dt / sV
                phys = shadow_nll(shadows[0], g1, z) + shadow_nll(shadows[1], g2, z)
            loss = loss + gamma * phys / N
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_params, 1.)
            opt.step()
            total += loss.item()
        e += 1
        if e % 100 == 0:
            print(f'prgp_{method} epoch {e} loss {total / len(loader):.4f}', flush=True)
        if stop.update(total / len(loader)) if stop else e >= epochs:
            break

    v_hat = predict(models['v'], liks['v'], Z_all) * sV + mV
    if method == 'lwr':
        r_hat = predict(models['r'], liks['r'], Z_all) * sR + mR
        q_hat = predict(models['q'], liks['q'], Z_all) * sQ + mQ
        info = dict(residual='rho_t + q_x (Yuan et al. 2021 Eq. 47)', q_vs_rho_v_mae=float(np.abs(q_hat - r_hat * v_hat).mean()))
    else:
        r_hat = predict(models['r'], liks['r'], Z_all) * sR + mR
        info = dict(tau_s=float(1 + 119 * torch.sigmoid(tau_raw)), pressure_scale=kappa)
    info.update(v_free=float(v_free), rho_jam=float(rho_jam), shadow_scale=[float(k.outputscale) for k in shadows],
                lengthscale={f: models[f].covar_module.base_kernel.lengthscale.detach().cpu().ravel().tolist() for f in fields},
                epochs_run=e)
    if stop:
        info['training'] = stop.summary()
        print(f'prgp_{method} stopped at epoch {e}, converged {stop.converged()}', flush=True)
    return np.stack([r_hat, v_hat], -1).reshape(obs.shape), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('case')
    ap.add_argument('method', choices=['gprot', 'prgp_lwr', 'prgp_arz'])
    ap.add_argument('--lr', type=float, default=1e-2)
    ap.add_argument('--epochs', type=int, default=500)
    ap.add_argument('--gamma', type=float, default=1.)
    ap.add_argument('--pseudo', type=int, default=10)
    ap.add_argument('--tag', default='')
    ap.add_argument('--converge', action='store_true')
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        prefer_blocking_sync()
    coords, truth, obs, heldout, dt, dx = load_case(a.dataset, a.case)
    t0 = time.time()
    if a.method == 'gprot':
        pred, info = gp_rotated(coords, obs, dt, dx, device, converge=a.converge)
    else:
        pred, info = prgp(a.method.removeprefix('prgp_'), coords, obs, dt, dx, device, lr=a.lr, epochs=a.epochs, gamma=a.gamma,
                          pseudo=a.pseudo, converge=a.converge)
        info.update(lr=a.lr, epochs=a.epochs, gamma=a.gamma, pseudo=a.pseudo)
    info['converge_rule'] = (GPROT_CONVERGE if a.method == 'gprot' else PRGP_CONVERGE) if a.converge else None
    result = dict(dataset=a.dataset, case=a.case, method=a.method, seconds=time.time() - t0,
                  scores=score(truth, pred, heldout), dt=dt, dx=dx, info=info)
    out = OUT / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'{a.method}{a.tag}_{a.case}.npz', prediction=pred)
    (out / f'{a.method}{a.tag}_{a.case}.json').write_text(json.dumps(result, indent=1))
    print('RESULT', json.dumps(result['scores']), flush=True)


if __name__ == '__main__':
    main()
