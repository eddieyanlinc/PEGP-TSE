import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from revision_cases import load_case, score
from pegp_fit import DEFAULTS, fit_model, model_info, predict, prefer_blocking_sync

OUTPUTS = dict(lwr=('density', 'speed'), arz=('w1', 'w2'))


def shares(mean, phys, res, names):
    out = {}
    for k, name in enumerate(names):
        m, p, r = mean[:, k], phys[:, k], res[:, k]
        e = m @ m
        out[name] = dict(S_phys=float(m @ p / e), S_res=float(m @ r / e), E_phys=float(p @ p / e), E_res=float(r @ r / e))
    e = (mean * mean).sum()
    s_phys, s_res = float((mean * phys).sum() / e), float((mean * res).sum() / e)
    out['joint'] = dict(S_phys=s_phys, S_res=s_res, ratio_res_phys=s_res / s_phys,
                        E_phys=float((phys * phys).sum() / e), E_res=float((res * res).sum() / e))
    return out


def centered(K):
    return K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()


def similarity(Kp, Kr, rank):
    Kp, Kr = centered(Kp), centered(Kr)
    cka = float((Kp * Kr).sum() / np.sqrt((Kp * Kp).sum() * (Kr * Kr).sum()))
    lp, Up = np.linalg.eigh(Kp)
    lr, Ur = np.linalg.eigh(Kr)
    Up, Ur = Up[:, -rank:], Ur[:, -rank:]
    cos = np.clip(np.linalg.svd(Up.T @ Ur, compute_uv=False), 0., 1.)
    angles = np.degrees(np.arccos(cos))
    return dict(cka=cka, angles_deg=angles.tolist(), min_deg=float(angles.min()), max_deg=float(angles.max()),
                trace_fraction_phys=float(lp[-rank:].sum() / lp.clip(0).sum()),
                trace_fraction_res=float(lr[-rank:].sum() / lr.clip(0).sum()))


def regime_cells(truth, n, q_lo, q_hi, seed):
    speed = truth[..., 1]
    lo, hi = np.nanquantile(speed, q_lo), np.nanquantile(speed, q_hi)
    rng = np.random.default_rng(seed)
    out = {}
    for name, mask in (('free', speed >= hi), ('congested', speed <= lo)):
        cells = np.argwhere(mask & np.isfinite(speed))
        pick = cells[rng.choice(len(cells), min(n, len(cells)), replace=False)]
        out[name] = (pick, dict(threshold_mps=float(hi if name == 'free' else lo), available=int(len(cells))))
    return out


def component_diagnostics(model, a, coords, truth, heldout, grid, device):
    result = {}
    with torch.no_grad():
        factors = model.inducing()
        parts = [[], [], []]
        for chunk in torch.as_tensor(grid, dtype=torch.float64, device=device).split(2048):
            mean, _, (phys, res) = model.moments(chunk, factors)
            for store, v in zip(parts, (mean, phys, res)):
                store.append(v.cpu().numpy())
        mean, phys, res = (np.concatenate(p) for p in parts)
        names = OUTPUTS[a.method]
        result['decomposition_max_abs_error'] = float(np.abs(mean - phys - res).max())
        result['shares'] = dict(all=shares(mean, phys, res, names),
                                unobserved=shares(*(v[heldout.reshape(-1)] for v in (mean, phys, res)), names))

        result['similarity'] = {}
        for regime, (cells, meta) in regime_cells(truth, a.n_region, a.q_lo, a.q_hi, a.sample_seed).items():
            pts = torch.as_tensor(coords[cells[:, 0], cells[:, 1]], dtype=torch.float64, device=device)
            n = len(pts)
            x = torch.cat([pts, pts])
            tasks = torch.cat([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)]).to(device)
            Kp, Kr = (K.cpu().numpy() for K in model.kernel(x, tasks, x, tasks))
            result['similarity'][regime] = dict(n_cells=n, rows=2 * n, rank=a.rank, **meta,
                                                **similarity(Kp, Kr, a.rank))
    return result


def run(a):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        prefer_blocking_sync()
    coords, truth, obs, heldout, dt, dx = load_case(a.dataset, a.case)
    seen = np.isfinite(obs[..., 0])
    cfg = {**DEFAULTS, **json.loads(a.cfg)}
    t0 = time.time()
    model, history = fit_model(a.method, (coords[seen], obs[seen]), dt, dx, cfg, device, a.seed)
    grid = coords.reshape(-1, 2)
    pred = predict(model, grid, device).reshape(truth.shape)
    name = f'pegp_{a.method}_full'
    result = dict(dataset=a.dataset, case=a.case, method=name, cfg=cfg, seed=a.seed,
                  scores=score(truth, pred, heldout), info=model_info(model, a.method, history))
    if not np.isfinite(pred).all():
        raise FloatingPointError('nonfinite predictions')

    if a.method == 'arz':
        rho0, v0 = model.reference.tolist()
        kappa = model.pressure_scale
        result['characteristic_speeds_mps'] = dict(lambda1=v0, lambda2=v0 - kappa * rho0 ** 2, rho0=rho0, v0=v0, kappa=kappa)
    else:
        cf, cb = model.log_wave.detach().exp().tolist()
        result['characteristic_speeds_mps'] = dict(forward=cf, backward=-cb, forward_weight=float(model.weight_logit.sigmoid()))

    result.update(component_diagnostics(model, a, coords, truth, heldout, grid, device))
    result['seconds'] = time.time() - t0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.save_model:
        torch.save(dict(state=model.state_dict(), method=a.method, cfg=cfg, dt=dt, dx=dx), out.with_suffix('.pt'))
    out.write_text(json.dumps(result, indent=1))
    print('RESULT', json.dumps(dict(scores=result['scores'],
                                    joint=result.get('shares', {}).get('all', {}).get('joint'),
                                    cka={r: v['cka'] for r, v in result.get('similarity', {}).items()})), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='action', required=True)
    r = sub.add_parser('run')
    r.add_argument('method', choices=['arz', 'lwr'])
    r.add_argument('--dataset', default='highd_20m10s')
    r.add_argument('--case', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--cfg', required=True)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--n-region', type=int, default=400)
    r.add_argument('--rank', type=int, default=5)
    r.add_argument('--q-lo', type=float, default=.3)
    r.add_argument('--q-hi', type=float, default=.7)
    r.add_argument('--sample-seed', type=int, default=0)
    r.add_argument('--save-model', action='store_true')
    a = ap.parse_args()
    run(a)
