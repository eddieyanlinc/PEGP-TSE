import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from revision_cases import load_case, score, station_grid
from calibration import calibrate_pressure
from training_utils import Plateau, prefer_blocking_sync

ADAM_CONVERGE = dict(window=500, tol=.005, max_epochs=30000)
LBFGS_TOL, LBFGS_ROUNDS = 1e-3, 10


class Net(nn.Module):
    def __init__(self, freqs=(1, 2, 4, 8, 16), width=64, depth=4):
        super().__init__()
        self.register_buffer('freqs', torch.tensor(freqs, dtype=torch.float32) * math.pi)
        layers, d = [], 2 + 4 * len(freqs)
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, 2))
        self.f = nn.Sequential(*layers)

    def forward(self, z):
        a = z[..., None] * self.freqs
        return self.f(torch.cat([z, torch.sin(a).flatten(1), torch.cos(a).flatten(1)], 1))


def run(dataset, case, method, *, epochs=3000, warmup=1000, ramp=500, beta=.5, lr=1e-3, aux_ratio=.8,
        lbfgs_iter=300, seed=42, device=None, converge=False, tag=''):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda':
        prefer_blocking_sync()
    torch.manual_seed(seed)
    np.random.seed(seed)
    coords, truth, obs, heldout, dt, dx = load_case(dataset, case)
    nt, nx = truth.shape[:2]
    T, X = (nt - 1) * dt, (nx - 1) * dx
    seen = np.isfinite(obs[..., 0])
    f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)

    def to_z(c):
        return np.stack([2 * c[..., 0] / (nt - 1) - 1, 2 * c[..., 1] / (nx - 1) - 1], -1)
    obs_rho, obs_u = obs[seen].T
    m_rho, s_rho, m_u, s_u = obs_rho.mean(), obs_rho.std(), obs_u.mean(), obs_u.std()
    z_obs, y_obs = f32(to_z(coords[seen])), f32(obs[seen])
    all_z = to_z(coords.reshape(-1, 2))
    n_aux = int(aux_ratio * len(all_z))
    if station_grid(coords):
        aux_z = np.random.default_rng(seed).uniform(-1, 1, (n_aux, 2))
    else:
        aux_z = all_z[np.random.default_rng(seed).choice(len(all_z), n_aux, replace=False)]
    z_aux = f32(aux_z).requires_grad_(True)

    slope, jam = np.polyfit(obs_u, obs_rho, 1)
    v_free0, rho_jam0 = -jam / slope, jam
    net = Net().to(device)
    log_vf = nn.Parameter(f32(math.log(v_free0)))
    log_rj = nn.Parameter(f32(math.log(rho_jam0)))
    extra = [log_vf, log_rj]
    if method == 'arz':
        kappa = calibrate_pressure(obs[seen])
        tau_raw = nn.Parameter(f32(0.))
        with torch.no_grad():
            tau_raw.fill_(math.log((20 - 1) / (120 - 20)))
        extra.append(tau_raw)

    def fields(z):
        o = net(z)
        return m_rho + s_rho * o[:, 0], m_u + s_u * o[:, 1]

    def grad(f, z):
        g = torch.autograd.grad(f.sum(), z, create_graph=True)[0]
        return g[:, 0] * 2 / T, g[:, 1] * 2 / X

    def V(rho):
        return log_vf.exp() * (1 - rho / log_rj.exp())

    def data_loss():
        rho, u = fields(z_obs)
        return (((rho - y_obs[:, 0]) / s_rho) ** 2).mean() + (((u - y_obs[:, 1]) / s_u) ** 2).mean()

    def physics_loss():
        rho, u = fields(z_aux)
        rho_t, _ = grad(rho, z_aux)
        _, q_x = grad(rho * u, z_aux)
        mass = (rho_t + q_x) * dt / s_rho
        if method == 'lwr':
            closure = (u - V(rho)) / s_u
            return (mass ** 2).mean() + (closure ** 2).mean()
        w = u + kappa * rho ** 2 / 2
        w_t, w_x = grad(w, z_aux)
        tau = 1 + 119 * torch.sigmoid(tau_raw)
        momentum = (w_t + u * w_x - (V(rho) - u) / tau) * dt / s_u
        return (mass ** 2).mean() + (momentum ** 2).mean()

    params = list(net.parameters()) + extra
    opt = torch.optim.Adam(params, lr=lr)
    history = []
    t0 = time.time()
    stop = (Plateau(window=ADAM_CONVERGE['window'], tol=ADAM_CONVERGE['tol'], min_steps=epochs - warmup - ramp,
                    max_steps=ADAM_CONVERGE['max_epochs'] - warmup - ramp) if converge else None)
    epoch = 0
    while True:
        epoch += 1
        if epoch <= warmup:
            weight = 0.
        elif epoch <= warmup + ramp:
            weight = beta * .5 * (1 - math.cos(math.pi * (epoch - warmup) / ramp))
        else:
            weight = beta
        opt.zero_grad()
        ld = data_loss()
        lp = physics_loss() if weight > 0 else torch.zeros((), device=device)
        loss = ld + weight * lp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if epoch % 250 == 0 or epoch == 1:
            history.append(dict(epoch=epoch, data=float(ld.detach()), physics=float(lp.detach()), weight=weight))
            print(json.dumps(history[-1]), flush=True)
        if stop is None:
            if epoch >= epochs:
                break
        elif epoch > warmup + ramp and stop.update(loss.item()):
            break

    lbfgs_rounds = []
    if lbfgs_iter:
        lbfgs = torch.optim.LBFGS(params, max_iter=lbfgs_iter, history_size=50, tolerance_grad=1e-7,
                                  tolerance_change=1e-9, line_search_fn='strong_wolfe')
        def closure():
            lbfgs.zero_grad()
            loss = data_loss() + beta * physics_loss()
            loss.backward()
            return loss
        before = float(data_loss() + beta * physics_loss().detach())
        for _ in range(LBFGS_ROUNDS if converge else 1):
            lbfgs.step(closure)
            after = float(data_loss() + beta * physics_loss().detach())
            lbfgs_rounds.append(after)
            print(json.dumps(dict(stage='lbfgs', data=float(data_loss()), physics=float(physics_loss().detach()))), flush=True)
            if not before - after >= LBFGS_TOL * abs(before):
                break
            before = after
    training = None
    if converge:
        adam = stop.summary()
        training = dict(adam_epochs=epoch, adam=adam, lbfgs_rounds=lbfgs_rounds,
                        lbfgs_converged=len(lbfgs_rounds) < LBFGS_ROUNDS, converged=adam['converged'] and len(lbfgs_rounds) < LBFGS_ROUNDS,
                        rule=dict(ADAM_CONVERGE, lbfgs_tol=LBFGS_TOL, lbfgs_rounds=LBFGS_ROUNDS))
        print(f'pinn_{method} Adam stopped at epoch {epoch} (converged {adam["converged"]}), '
              f'{len(lbfgs_rounds)} L-BFGS rounds', flush=True)

    with torch.no_grad():
        preds = [torch.stack(fields(c), -1).cpu().numpy() for c in f32(all_z).split(8192)]
    prediction = np.concatenate(preds).reshape(truth.shape).astype(np.float64)
    result = dict(dataset=dataset, case=case, method=f'pinn_{method}', seconds=time.time() - t0,
                  scores=score(truth, prediction, heldout), dt=dt, dx=dx,
                  fd=dict(v_free=float(log_vf.exp()), rho_jam=float(log_rj.exp()), init=[float(v_free0), float(rho_jam0)]),
                  hyper=dict(epochs=epochs, warmup=warmup, ramp=ramp, beta=beta, lr=lr, aux_ratio=aux_ratio,
                             lbfgs_iter=lbfgs_iter, seed=seed), history=history, training=training)
    if method == 'arz':
        result.update(pressure_scale=kappa, tau_s=float(1 + 119 * torch.sigmoid(tau_raw)))
    out = Path(__file__).resolve().parents[1] / 'runs' / 'baselines' / dataset
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'pinn_{method}{tag}_{case}.npz', prediction=prediction)
    (out / f'pinn_{method}{tag}_{case}.json').write_text(json.dumps(result, indent=1))
    print('RESULT', json.dumps(result['scores']), flush=True)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('case')
    ap.add_argument('method', choices=['lwr', 'arz'])
    ap.add_argument('--epochs', type=int, default=3000)
    ap.add_argument('--lbfgs-iter', type=int, default=300)
    ap.add_argument('--converge', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    run(a.dataset, a.case, a.method, epochs=a.epochs, lbfgs_iter=a.lbfgs_iter, converge=a.converge, tag=a.tag)
