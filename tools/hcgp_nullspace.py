import argparse
import hashlib
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from arz_nullspace import ARZ, operator
from revision_cases import highd_probe_cells, load_case, score, sweep_cases
from run_mitra_nullspace import frozen_arz as _mitra_frozen_arz

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'runs' / 'hcgp_cache'
RATES = tuple(int(r) for r in os.environ.get('HCGP_RATES', '20,30,40,50').split(','))
MITRA_PARAMS = ROOT / 'configs' / 'mitra_nullspace' / 'arz_parameters.json'
PARAMS = Path(os.environ.get('HCGP_ARZ_PARAMS', MITRA_PARAMS))
REF_KEYS = ('rho0_veh_km', 'tau', 'stencil')
GRID = dict(rho0_veh_km=[36., 40., None, 70., 90., 110., 114.], tau=[41., None, 164., 328., 656., 1312., 2624.],
            stencil=['central'], len_t=[1, 2, 4, 8, 16, 32, 64], len_x=[1, 2, 4, 8, 16, 32, 64], snr=[.1, .3, 1, 3, 10, 30])
NUGGET = 1e-6


def rho0_range(p):
    return -1000 * p['c1'] / p['kappa'], -1000 * p['c0'] / p['c1']


def _scale_rho0(grid):
    if PARAMS.resolve() == MITRA_PARAMS.resolve():
        return grid
    (lo0, hi0), (lo, hi) = (rho0_range(json.loads(p.read_text())['parameters']) for p in (MITRA_PARAMS, PARAMS))
    vals = [None if v is None else round(lo + (v - lo0) / (hi0 - lo0) * (hi - lo), 1) for v in grid['rho0_veh_km']]
    return dict(grid, rho0_veh_km=vals)


GRID = _scale_rho0(GRID)


def frozen_arz(**override):
    if PARAMS.resolve() == MITRA_PARAMS.resolve():
        return _mitra_frozen_arz(**override)
    p = json.loads(PARAMS.read_text())['parameters']
    kw = dict(c0=p['c0'], c1=p['c1'], kappa=p['kappa'], tau=p['tau'], rho0=p['rho0'], alpha=p['alpha'], s_ref=p['s_ref'])
    kw.update(override)
    if 'rho0' in override:
        kw['alpha'] = None
    return ARZ(**kw)


def write_merged(path, new):
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        if isinstance(new, dict):
            new = {**old, **new}
        else:
            done = {r['case'] for r in new}
            new = [r for r in old if r['case'] not in done] + new
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(new, indent=1))


def arz_for(cfg):
    over = {}
    if cfg.get('rho0_veh_km') is not None:
        over['rho0'] = cfg['rho0_veh_km'] / 1000
    if cfg.get('tau') is not None:
        over['tau'] = cfg['tau']
    arz = frozen_arz(**over)
    if arz.check():
        raise ValueError(f'inadmissible reference {cfg}: {arz.check()}')
    return arz


def null_basis(shape, dt, dx, arz, stencil, tol=1e-10):
    key = json.dumps(dict(shape=list(shape), dt=dt, dx=dx, stencil=stencil,
                          arz={k: round(float(v), 12) for k, v in arz.describe().items() if isinstance(v, float)}), sort_keys=True)
    path = CACHE / (hashlib.sha1(key.encode()).hexdigest()[:16] + '.npz')
    if path.exists():
        z = np.load(path)
        return z['B'], json.loads(str(z['info']))
    L, _ = operator(np.ones(shape, dtype=bool), dt, dx, arz, stencil)
    A = (dt * arz.s_ref) * L.toarray()
    try:
        import torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        _, s, Vh = torch.linalg.svd(torch.as_tensor(A, device=dev), full_matrices=True)
        s, V = s.cpu().numpy(), Vh.cpu().numpy().T
    except ImportError:
        import scipy.linalg as sla
        _, s, Vh = sla.svd(A, full_matrices=True)
        V = Vh.T
    n = A.shape[1]
    rank = int((s > tol * s[0]).sum())
    B = np.ascontiguousarray(V[:, rank:])
    info = dict(key=json.loads(key), N_state=n, M_rows=int(A.shape[0]), rank=rank, null_dim=n - rank,
                s_max=float(s[0]), s_min_kept=float(s[rank - 1]), s_max_dropped=float(s[rank]) if rank < len(s) else 0.,
                AB_rel=float(np.linalg.norm(A @ B) / (np.linalg.norm(A) * np.sqrt(B.shape[1]))),
                orthonormality=float(np.abs(B.T @ B - np.eye(B.shape[1])).max()))
    if info['AB_rel'] > 1e-10 or info['orthonormality'] > 1e-10:
        raise RuntimeError(f'null basis check failed: {info}')
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, B=B, info=json.dumps(info))
    return B, info


def se(n, length):
    i = np.arange(n)
    return np.exp(-.5 * ((i[:, None] - i[None, :]) / length) ** 2)


def prior_precision(B, shape, len_t, len_x, nugget=NUGGET):
    nt, nx = shape
    et, Qt = np.linalg.eigh(se(nt, len_t))
    ex, Qx = np.linalg.eigh(se(nx, len_x))
    w = 1 / np.sqrt(np.clip(et, 0, None)[:, None] * np.clip(ex, 0, None)[None, :] + nugget)
    d, N = B.shape[1], nt * nx
    G = np.zeros((d, d))
    for comp in range(2):
        X = B[comp * N:(comp + 1) * N].reshape(nt, nx, d)
        Y = np.matmul(Qt.T, (X.transpose(2, 0, 1) @ Qx))
        Y = (Y * w[None]).reshape(d, N)
        G += Y @ Y.T
    return .5 * (G + G.T)


def rows(cells, N):
    return np.concatenate([cells, N + cells])


def to_state(arz, vals):
    W1, W2 = arz.to_W(vals[:, 0] / 1000, vals[:, 1])
    return np.concatenate([W1, W2]) / arz.s_ref


def state_error(arz, z, truth, cells):
    zc = z[rows(cells, len(z) // 2)]
    return float(np.sqrt(np.mean((zc - to_state(arz, truth.reshape(-1, 2)[cells])) ** 2)))


def to_physical(arz, zq):
    n = len(zq) // 2
    w0 = arz.w0()
    w1, w2 = arz.s_ref * zq[:n] + w0[0], arz.s_ref * zq[n:] + w0[1]
    p = w1 - w2
    return np.stack([1000 * np.sqrt(2 * np.clip(p, 0, None) / arz.kappa), w2], 1), int((p < 0).sum())


class Reference:

    def __init__(self, D, cfg, train_cells, train_vals):
        self.arz = arz_for(cfg)
        self.B, self.info = null_basis(D['shape'], D['dt'], D['dx'], self.arz, cfg['stencil'])
        self.N = D['shape'][0] * D['shape'][1]
        H = self.B[rows(train_cells, self.N)]
        self.HtH, self.Hty = H.T @ H, H.T @ to_state(self.arz, train_vals)

    def predict(self, G, snr, cells):
        s2 = 1 / snr ** 2
        c = np.linalg.solve(G + self.HtH / s2, self.Hty / s2)
        pred, clipped = to_physical(self.arz, self.B[rows(cells, self.N)] @ c)
        return pred, clipped, c


def probe_fold(dataset, case, seen, seed=0, val_probes=.2):
    rng = np.random.default_rng(seed)
    probes, cells = highd_probe_cells(dataset, case)
    held = rng.choice(probes, max(1, int(round(val_probes * len(probes)))), replace=False)
    held_set = set(held.tolist())
    held_cells = np.any([cells[p] for p in held], axis=0)
    kept_cells = np.any([cells[p] for p in probes if p not in held_set] or [np.zeros_like(seen)], axis=0)
    return (held_cells & ~kept_cells)[seen]


def val_scores(truth, pred):
    err = pred - truth
    return {n: dict(mae=float(np.abs(err[:, i]).mean()), rmse=float(np.sqrt((err[:, i] ** 2).mean())))
            for i, n in enumerate(('density', 'speed'))}


def case_data(dataset, case):
    coords, truth, obs, heldout, dt, dx = load_case(dataset, case)
    seen = np.isfinite(obs[..., 0])
    flat = np.arange(seen.size).reshape(seen.shape)
    return dict(truth=truth, heldout=heldout, dt=dt, dx=dx, seen=seen, shape=seen.shape, cells=flat[seen], vals=obs[seen])


def configs(grid):
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())]


def select_case(dataset, case, grid, out):
    out = Path(out)
    if out.exists() and 'results' in json.loads(out.read_text()):
        return str(out)
    D = case_data(dataset, case)
    fold = probe_fold(dataset, case, D['seen'])
    if not fold.any() or fold.all():
        raise ValueError(f'{dataset} {case}: empty validation or training set')
    spread = D['vals'][~fold].std(0)
    kern = {k: grid[k] for k in ('len_t', 'len_x')}
    results, t0 = [], time.time()
    for ref_cfg in configs({k: grid[k] for k in REF_KEYS}):
        ref = Reference(D, ref_cfg, D['cells'][~fold], D['vals'][~fold])
        for k_cfg in configs(kern):
            G = prior_precision(ref.B, D['shape'], k_cfg['len_t'], k_cfg['len_x'])
            for snr in grid['snr']:
                pred, clipped, _ = ref.predict(G, snr, D['cells'][fold])
                val = val_scores(D['vals'][fold], pred)
                results.append(dict(cfg=dict(ref_cfg, **k_cfg, snr=snr), val=val, clipped_pressure_cells=clipped,
                                    criterion=val['density']['rmse'] / spread[0] + val['speed']['rmse'] / spread[1]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(dataset=dataset, case=case, method='hcgp', spread=spread.tolist(),
                                   validation=dict(mode='probe', seed=0, val_probes=.2, cells=int(fold.sum()), observed=int(len(fold))),
                                   null_dim=int(ref.B.shape[1]), seconds=time.time() - t0, results=results,
                                   best=min(results, key=lambda r: r['criterion'])), indent=1))
    return str(out)


def refit_case(dataset, case, cfg, out):
    D = case_data(dataset, case)
    ref = Reference(D, cfg, D['cells'], D['vals'])
    G = prior_precision(ref.B, D['shape'], cfg['len_t'], cfg['len_x'])
    pred, clipped, c = ref.predict(G, cfg['snr'], np.arange(ref.N))
    pred = pred.reshape(D['truth'].shape)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), prediction=pred, z=ref.B @ c)
    out.write_text(json.dumps(dict(dataset=dataset, case=case, method=out.stem.rsplit('_', 1)[0], cfg=cfg,
                                   scores=score(D['truth'], pred, D['heldout']),
                                   info=dict(clipped_pressure_cells=clipped, negative_speed_cells=int((pred[..., 1] < 0).sum()),
                                             basis=ref.info, arz=ref.arz.describe())), indent=1))
    return str(out)


def sweep(a):
    base = ROOT / 'runs' / f'sweep_{a.dataset}'
    select_dir = base / 'select_probe_hcgp'
    out_dir = base / 'hcgp'
    cases = [c for r in RATES for c in sweep_cases(a.dataset, r)]
    grid = json.loads(a.grid) if a.grid else GRID
    D0 = case_data(a.dataset, cases[0])
    for ref_cfg in configs({k: grid[k] for k in REF_KEYS}):
        null_basis(D0['shape'], D0['dt'], D0['dx'], arz_for(ref_cfg), ref_cfg['stencil'])
    with ProcessPoolExecutor(a.workers) as ex:
        for path in ex.map(select_case, [a.dataset] * len(cases), cases, [grid] * len(cases),
                           [select_dir / f'hcgp_{c}.json' for c in cases]):
            print('validated', path, flush=True)
    selection, jobs = {}, []
    for r in RATES:
        cs = sweep_cases(a.dataset, r)
        per = {}
        for c in cs:
            for row in json.loads((select_dir / f'hcgp_{c}.json').read_text())['results']:
                per.setdefault(json.dumps(row['cfg'], sort_keys=True), []).append(row['criterion'])
        ranking = sorted((float(np.mean(v)), k) for k, v in per.items() if len(v) == len(cs))
        selection[str(r)] = dict(best=json.loads(ranking[0][1]), criterion=ranking[0][0], selected_on=cs,
                                 top=[dict(criterion=m, cfg=json.loads(k)) for m, k in ranking[:10]])
        for c in cs:
            jobs.append((a.dataset, c, selection[str(r)]['best'], out_dir / f'hcgp_{c}.json'))
    write_merged(select_dir / 'selection.json', selection)
    with ProcessPoolExecutor(a.workers) as ex:
        for path in ex.map(refit_case, *zip(*jobs)):
            print('refit', path, flush=True)


def null_space_floor(a):
    refs = configs({k: GRID[k] for k in REF_KEYS})
    cases = [c for r in RATES for c in sweep_cases(a.dataset, r)]
    data = {}
    for c in cases:
        D = case_data(a.dataset, c)
        data[c] = (D, np.flatnonzero((D['heldout'] & np.isfinite(D['truth'][..., 1])).ravel()))
    per = {c: {} for c in cases}
    for ref in refs:
        arz = arz_for(ref)
        D0 = data[cases[0]][0]
        B, _ = null_basis(D0['shape'], D0['dt'], D0['dx'], arz, ref['stencil'])
        N = D0['shape'][0] * D0['shape'][1]
        for c in cases:
            D, cells = data[c]
            y = to_state(arz, D['truth'].reshape(-1, 2)[cells])
            Bt = B[rows(cells, N)]
            if not (np.isfinite(Bt).all() and np.isfinite(y).all()):
                raise ValueError(f'non-finite basis or state rows: case {c}, reference {ref}')
            try:
                coef, *_ = np.linalg.lstsq(Bt, y, rcond=None)
            except np.linalg.LinAlgError:
                import scipy.linalg as sla
                coef = sla.lstsq(Bt, y, lapack_driver='gelsy')[0]
            per[c][json.dumps(ref, sort_keys=True)] = (float(np.linalg.norm(y - Bt @ coef) / np.sqrt(len(y))),
                                                       float(np.linalg.norm(y) / np.sqrt(len(y))))
    rows_out = []
    for c in cases:
        best = min(per[c], key=lambda k: per[c][k][0])
        rows_out.append(dict(case=c, test_cells=int(len(data[c][1])), floor=per[c][best][0], floor_reference=json.loads(best),
                             floors={k: v[0] for k, v in per[c].items()}))
        print({k: v for k, v in rows_out[-1].items() if k != 'floors'}, flush=True)
    write_merged(ROOT / 'runs' / f'sweep_{a.dataset}' / 'hcgp' / 'test_floor.json', rows_out)


def synthetic(a):
    from scipy.linalg import cholesky, solve_triangular
    shape, dt, dx = (90, 44), 10., 20.
    cfg = dict(rho0_veh_km=None, tau=None, stencil='central')
    arz = arz_for(cfg)
    B, binfo = null_basis(shape, dt, dx, arz, 'central')
    G = prior_precision(B, shape, 8, 8)
    rng = np.random.default_rng(1)
    c_true = solve_triangular(cholesky(G), rng.standard_normal(G.shape[0]))
    z = B @ c_true
    z *= .1 / np.sqrt(np.mean(z ** 2))
    N = shape[0] * shape[1]
    truth, _ = to_physical(arz, z)
    w0 = arz.w0()
    ok = (arz.s_ref * (z[:N] - z[N:]) + w0[0] - w0[1]) > 0
    cells = np.sort(rng.choice(np.flatnonzero(ok), int(.2 * N), replace=False))
    D = dict(shape=shape, dt=dt, dx=dx)
    ref = Reference(D, cfg, cells, truth[cells])
    pred, _, c = ref.predict(G, 1e4, np.arange(N))
    A = (dt * arz.s_ref) * operator(np.ones(shape, dtype=bool), dt, dx, arz, 'central')[0]
    zp = B @ c
    rest = np.setdiff1d(np.flatnonzero(ok), cells)
    res = dict(null_dim=int(B.shape[1]), basis=binfo, observed_cells=int(len(cells)),
               Az_rel=float(np.linalg.norm(A @ zp) / (np.sqrt((A.multiply(A)).sum()) * np.linalg.norm(zp))),
               speed_rmse_unobserved=float(np.sqrt(np.mean((pred[rest, 1] - truth[rest, 1]) ** 2))),
               speed_rms=float(np.sqrt(np.mean((truth[rest, 1] - arz.v0) ** 2))),
               density_rmse_unobserved=float(np.sqrt(np.mean((pred[rest, 0] - truth[rest, 0]) ** 2))))
    res['passed'] = bool(res['Az_rel'] < 1e-10 and res['speed_rmse_unobserved'] < .05 * res['speed_rms'])
    print(json.dumps(res, indent=1))
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / 'synthetic_check.json').write_text(json.dumps(res, indent=1))
    if not res['passed']:
        raise SystemExit('synthetic check FAILED')


def calibrate(a):
    out = ROOT / 'configs' / 'hcgp_arz' / f'{a.dataset}.json'
    if out.exists():
        print('exists:', out, json.loads(out.read_text())['parameters'])
        return
    proto = json.loads(MITRA_PARAMS.read_text())['protocol']
    D = case_data(a.dataset, sweep_cases(a.dataset, RATES[0])[0])
    t = D['truth'].reshape(-1, 2)
    t = t[np.isfinite(t).all(1)]
    rho, v = t[:, 0] / 1000, t[:, 1]
    rho0, v0 = float(rho.mean()), float(v.mean())
    c1 = float(((rho - rho0) * (v - v0)).sum() / ((rho - rho0) ** 2).sum())
    c0 = v0 - c1 * rho0
    kappa = c1 / (proto['alpha'] * rho0)
    arz = ARZ(c0=c0, c1=c1, kappa=kappa, tau=proto['tau_s'], rho0=rho0, alpha=proto['alpha'], s_ref=proto['s_ref_mps'])
    desc = arz.describe()
    if desc['issues']:
        raise RuntimeError(f'{a.dataset}: inadmissible calibration: {desc["issues"]}')
    res = dict(dataset=a.dataset, protocol={k: v for k, v in proto.items() if not isinstance(v, str)}, parameters=desc,
               rho0_admissible_veh_km=list(rho0_range(desc)), cells=int(len(rho)),
               fit_rmse_mps=float(np.sqrt(np.mean((v - c0 - c1 * rho) ** 2))))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['synthetic', 'sweep', 'floor', 'calibrate'])
    ap.add_argument('--dataset', default='mitra_t4')
    ap.add_argument('--grid')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.action == 'synthetic':
        synthetic(a)
    elif a.action == 'sweep':
        sweep(a)
    elif a.action == 'calibrate':
        calibrate(a)
    else:
        null_space_floor(a)


if __name__ == '__main__':
    main()
