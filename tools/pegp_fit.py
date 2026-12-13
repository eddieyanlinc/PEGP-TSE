import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from revision_cases import load_case, score
from revision_pegp import JointPEGP
from calibration import calibrate_pressure


def prefer_blocking_sync():
    try:
        import ctypes
        ctypes.CDLL('libcudart.so.12').cudaSetDeviceFlags(4)
    except OSError:
        pass


def pressure_from_slow_wave(observed, c_slow):
    rho0, v0 = observed.mean(0)
    kappa = (v0 - c_slow) / rho0**2
    if not kappa > 0:
        raise ValueError('c_slow must be below the mean observed speed')
    return float(kappa)


DEFAULTS = dict(inducing=512, epochs=600, lr=0.01, batch=256, phys_init=0.5,
                len_init=[8, 6], res_len_init=[2.72, 2.72], refine_every=10, c_slow=None)


def fit_predict(method, coords, train_xy, query, dt, dx, cfg, device, seed):
    model, history = fit_model(method, train_xy, dt, dx, cfg, device, seed)
    return predict(model, query, device), model_info(model, method, history)


def fit_model(method, train_xy, dt, dx, cfg, device, seed):
    torch.manual_seed(seed)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
    x, y = tensor(train_xy[0]), tensor(train_xy[1])
    pressure = None
    if method == 'arz':
        pressure = (calibrate_pressure(train_xy[1]) if cfg['c_slow'] is None
                    else pressure_from_slow_wave(train_xy[1], cfg['c_slow']))
    sites = x[torch.randperm(len(x), device=device)[:cfg['inducing']]]
    model = JointPEGP(method, sites, y, dt, dx, pressure)
    with torch.no_grad():
        p = cfg['phys_init']
        model.physics_logit.fill_(math.log(p / (1 - p)))
        model.log_lengths.copy_(tensor(np.log(cfg['len_init'])))
        model.log_residual_lengths.copy_(tensor(np.log(cfg['res_len_init'])).expand_as(model.log_residual_lengths))
        if cfg.get('noise_init') is not None:
            model.log_noise_var.fill_(cfg['noise_init'])
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    history = []
    for epoch in range(cfg['epochs']):
        total = torch.zeros((), dtype=torch.float64, device=device)
        batches = torch.randperm(len(x), device=device).split(cfg['batch'])
        for subset in batches:
            opt.zero_grad()
            loss = model.objective(x[subset], y[subset], len(x))
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite objective')
            loss.backward()
            opt.step()
            total += loss.detach()
        history.append(float(total) / len(batches))
        if cfg['refine_every'] and (epoch + 1) % cfg['refine_every'] == 0:
            model.fit_variational_posterior(x, y, cfg['batch'])
    model.fit_variational_posterior(x, y, cfg['batch'])
    return model, history


def predict(model, query, device):
    preds = []
    with torch.no_grad():
        factors = model.inducing()
        for chunk in torch.as_tensor(query, dtype=torch.float64, device=device).split(2048):
            mean, cov, _ = model.moments(chunk, factors)
            preds.append(model.physical(mean, cov)[0].cpu().numpy())
    return np.concatenate(preds)


def model_info(model, method, history):
    info = dict(pressure_scale=model.pressure_scale, **model.kernel_scales())
    if method == 'arz':
        info.update(alpha=float(-model.alpha_logit.sigmoid()), tau_steps=float(model.log_tau.exp()))
    else:
        info.update(waves=model.log_wave.detach().exp().tolist(), forward_weight=float(model.weight_logit.sigmoid()))
    info['lengths'] = model.log_lengths.detach().exp().tolist()
    info['residual_lengths'] = model.log_residual_lengths.detach().exp().tolist()
    info['objective_history'] = history
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('method', choices=['arz', 'lwr'])
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--case', required=True)
    ap.add_argument('--cfg', default='{}')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        prefer_blocking_sync()
    coords, truth, obs, heldout, dt, dx = load_case(a.dataset, a.case)
    seen = np.isfinite(obs[..., 0])
    cfg = {**DEFAULTS, **json.loads(a.cfg)}
    t0 = time.time()
    pred, info = fit_predict(a.method, coords, (coords[seen], obs[seen]), coords.reshape(-1, 2), dt, dx, cfg, device,
                             a.seed)
    pred = pred.reshape(truth.shape)
    result = dict(dataset=a.dataset, case=a.case, method=f'pegp_{a.method}', cfg=cfg, seed=a.seed,
                  scores=score(truth, pred, heldout), info=info, seconds=time.time() - t0)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), prediction=pred)
    out.write_text(json.dumps(result, indent=1))
    print('RESULT', json.dumps(result['scores']), flush=True)


if __name__ == '__main__':
    main()
