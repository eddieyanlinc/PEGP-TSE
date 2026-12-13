import argparse
import hashlib
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from hcgp_nullspace import CACHE, NUGGET, RATES, case_data, probe_fold, se, val_scores, write_merged
from revision_cases import score, sweep_cases

ROOT = Path(__file__).resolve().parents[1]
REFS = ([dict(op='lwr1', lam=l, cf=None, cb=None) for l in (-8., -6., -5., -4., -3., -2., 0., 2., 5., 10., 15., 20., 25., 30.)]
        + [dict(op='lwr2', lam=None, cf=cf, cb=cb) for cf in (5., 10., 20., 30.) for cb in (2., 4., 6., 8.)])
KERNEL = dict(len_t=[1, 2, 4, 8, 16, 32, 64], len_x=[1, 2, 4, 8, 16, 32, 64], snr=[.1, .3, 1, 3, 10, 30])


def fd_fit(vals):
    rho, v = vals[:, 0] / 1000, vals[:, 1]
    gamma = float(((rho - rho.mean()) * (v - v.mean())).sum() / ((rho - rho.mean()) ** 2).sum())
    return float(rho.mean()), float(v.mean()), gamma


def operator(shape, dt, dx, ref):
    nt, nx = shape
    idx = np.arange(nt * nx).reshape(nt, nx)
    i, j = np.meshgrid(np.arange(1, nt - 1), np.arange(1, nx - 1), indexing='ij')
    i, j = i.ravel(), j.ravel()
    rows = np.arange(len(i))
    terms = []
    if ref['op'] == 'lwr1':
        lam = ref['lam']
        terms = [(1, 0, .5 / dt), (-1, 0, -.5 / dt), (0, 1, .5 * lam / dx), (0, -1, -.5 * lam / dx)]
    else:
        cf, cb = ref['cf'], ref['cb']
        a, b, c = 1 / dt ** 2, (cf - cb) / (4 * dt * dx), -cf * cb / dx ** 2
        terms = [(1, 0, a), (-1, 0, a), (0, 0, -2 * a - 2 * c), (0, 1, c), (0, -1, c),
                 (1, 1, b), (-1, -1, b), (1, -1, -b), (-1, 1, -b)]
    r = np.concatenate([rows] * len(terms))
    col = np.concatenate([idx[i + di, j + dj] for di, dj, _ in terms])
    val = np.concatenate([np.full(len(i), coef) for _, _, coef in terms])
    scale = dt if ref['op'] == 'lwr1' else dt ** 2
    return sp.csr_matrix((scale * val, (r, col)), shape=(len(i), nt * nx))


def null_basis(shape, dt, dx, ref, tol=1e-10):
    key = json.dumps(dict(kind='lwr', shape=list(shape), dt=dt, dx=dx, ref=ref), sort_keys=True)
    path = CACHE / ('lwr_' + hashlib.sha1(key.encode()).hexdigest()[:16] + '.npz')
    if path.exists():
        z = np.load(path)
        return z['B'], json.loads(str(z['info']))
    A = operator(shape, dt, dx, ref).toarray()
    try:
        import torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        _, s, Vh = torch.linalg.svd(torch.as_tensor(A, device=dev), full_matrices=True)
        s, V = s.cpu().numpy(), Vh.cpu().numpy().T
    except ImportError:
        import scipy.linalg as sla
        _, s, Vh = sla.svd(A, full_matrices=True)
        V = Vh.T
    rank = int((s > tol * s[0]).sum())
    B = np.ascontiguousarray(V[:, rank:])
    info = dict(key=json.loads(key), N=int(A.shape[1]), M=int(A.shape[0]), rank=rank, null_dim=int(B.shape[1]),
                s_max=float(s[0]), s_min_kept=float(s[rank - 1]), s_max_dropped=float(s[rank]) if rank < len(s) else 0.,
                AB_rel=float(np.linalg.norm(A @ B) / (np.linalg.norm(A) * np.sqrt(B.shape[1]))),
                orthonormality=float(np.abs(B.T @ B - np.eye(B.shape[1])).max()))
    if info['AB_rel'] > 1e-10 or info['orthonormality'] > 1e-10:
        raise RuntimeError(f'LWR null basis check failed: {info}')
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, B=B, info=json.dumps(info))
    return B, info


def prior_precision(B, shape, len_t, len_x, nugget=NUGGET):
    nt, nx = shape
    et, Qt = np.linalg.eigh(se(nt, len_t))
    ex, Qx = np.linalg.eigh(se(nx, len_x))
    w = 1 / np.sqrt(np.clip(et, 0, None)[:, None] * np.clip(ex, 0, None)[None, :] + nugget)
    d = B.shape[1]
    Y = np.matmul(Qt.T, B.reshape(nt, nx, d).transpose(2, 0, 1) @ Qx)
    Y = (Y * w[None]).reshape(d, nt * nx)
    G = Y @ Y.T
    return .5 * (G + G.T)


class Reference:
    def __init__(self, D, ref, train_cells, train_vals):
        self.ref = ref
        self.rho0, self.v0, self.gamma = fd_fit(np.asarray(train_vals))
        self.B, self.info = null_basis(D['shape'], D['dt'], D['dx'], ref)
        self.s = np.asarray(train_vals).std(0) * np.array([1e-3, 1.])
        k = self.gamma * self.s[0] / self.s[1]
        Bo = self.B[train_cells]
        y = np.concatenate([(train_vals[:, 0] / 1000 - self.rho0) / self.s[0], (train_vals[:, 1] - self.v0) / self.s[1]])
        H = np.vstack([Bo, k * Bo])
        self.HtH, self.Hty = H.T @ H, H.T @ y

    def predict(self, G, snr, cells):
        s2 = 1 / snr ** 2
        c = np.linalg.solve(G + self.HtH / s2, self.Hty / s2)
        u = self.B[cells] @ c
        drho = self.s[0] * u
        return np.stack([1000 * (self.rho0 + drho), self.v0 + self.gamma * drho], 1), c


def select_case(dataset, case, out):
    out = Path(out)
    if out.exists() and 'results' in json.loads(out.read_text()):
        return str(out)
    D = case_data(dataset, case)
    fold = probe_fold(dataset, case, D['seen'])
    spread = D['vals'][~fold].std(0)
    results, t0 = [], time.time()
    for ref in REFS:
        R = Reference(D, ref, D['cells'][~fold], D['vals'][~fold])
        for lt, lx in itertools.product(KERNEL['len_t'], KERNEL['len_x']):
            G = prior_precision(R.B, D['shape'], lt, lx)
            for snr in KERNEL['snr']:
                pred, _ = R.predict(G, snr, D['cells'][fold])
                val = val_scores(D['vals'][fold], pred)
                results.append(dict(cfg=dict(ref, len_t=lt, len_x=lx, snr=snr), val=val,
                                    criterion=val['density']['rmse'] / spread[0] + val['speed']['rmse'] / spread[1]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(dataset=dataset, case=case, method='hcgp_lwr', spread=spread.tolist(),
                                   validation=dict(mode='probe', seed=0, val_probes=.2, cells=int(fold.sum())),
                                   seconds=time.time() - t0, results=results,
                                   best=min(results, key=lambda r: r['criterion'])), indent=1))
    return str(out)


def refit_case(dataset, case, cfg, out):
    D = case_data(dataset, case)
    ref = {k: cfg[k] for k in ('op', 'lam', 'cf', 'cb')}
    R = Reference(D, ref, D['cells'], D['vals'])
    G = prior_precision(R.B, D['shape'], cfg['len_t'], cfg['len_x'])
    pred, c = R.predict(G, cfg['snr'], np.arange(D['shape'][0] * D['shape'][1]))
    pred = pred.reshape(D['truth'].shape)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), prediction=pred)
    out.write_text(json.dumps(dict(dataset=dataset, case=case, method=out.stem.rsplit('_', 1)[0], cfg=cfg,
                                   scores=score(D['truth'], pred, D['heldout']),
                                   info=dict(negative_density_cells=int((pred[..., 0] < 0).sum()),
                                             negative_speed_cells=int((pred[..., 1] < 0).sum()), basis=R.info,
                                             rho0=R.rho0, v0=R.v0, gamma=R.gamma)), indent=1))
    return str(out)


def sweep(a):
    base = ROOT / 'runs' / f'sweep_{a.dataset}'
    select_dir = base / 'select_probe_hcgp_lwr'
    cases = [c for r in RATES for c in sweep_cases(a.dataset, r)]
    D0 = case_data(a.dataset, cases[0])
    for ref in REFS:
        null_basis(D0['shape'], D0['dt'], D0['dx'], ref)
    with ProcessPoolExecutor(a.workers) as ex:
        for p in ex.map(select_case, [a.dataset] * len(cases), cases, [select_dir / f'hcgp_lwr_{c}.json' for c in cases]):
            print('validated', p, flush=True)
    selection, jobs = {}, []
    for r in RATES:
        cs = sweep_cases(a.dataset, r)
        per = {}
        for c in cs:
            for row in json.loads((select_dir / f'hcgp_lwr_{c}.json').read_text())['results']:
                per.setdefault(json.dumps(row['cfg'], sort_keys=True), []).append(row['criterion'])
        ranking = sorted((float(np.mean(v)), k) for k, v in per.items() if len(v) == len(cs))
        best = json.loads(ranking[0][1])
        selection[str(r)] = dict(best=best, criterion=ranking[0][0], selected_on=cs,
                                 top=[dict(criterion=m, cfg=json.loads(k)) for m, k in ranking[:10]])
        jobs += [(a.dataset, c, best, base / 'hcgp_lwr' / f'hcgp_lwr_{c}.json') for c in cs]
    write_merged(select_dir / 'selection.json', selection)
    with ProcessPoolExecutor(a.workers) as ex:
        for p in ex.map(refit_case, *zip(*jobs)):
            print('refit', p, flush=True)


def scales(dataset):
    D = case_data(dataset, f'{RATES[0]}')
    t = D['truth'].reshape(-1, 2)
    ok = np.isfinite(t).all(1)
    return t[ok].std(0)


def lwr_joint_rmse(truth, pred, cells, sc):
    e = (pred.reshape(-1, 2)[cells] - truth.reshape(-1, 2)[cells]) / sc
    return float(np.sqrt(np.mean(e ** 2)))


def null_space_floor(a):
    sc = scales(a.dataset)
    cases = [c for r in RATES for c in sweep_cases(a.dataset, r)]
    data = {}
    for c in cases:
        D = case_data(a.dataset, c)
        data[c] = (D, np.flatnonzero((D['heldout'] & np.isfinite(D['truth'][..., 1])).ravel()))
    per = {c: {} for c in cases}
    D0 = data[cases[0]][0]
    for ref in REFS:
        B, _ = null_basis(D0['shape'], D0['dt'], D0['dx'], ref)
        for c in cases:
            D, cells = data[c]
            n = len(cells)
            t = D['truth'].reshape(-1, 2)[cells]
            yd, yv = t[:, 0] / sc[0], t[:, 1] / sc[1]
            Bc = B[cells] - B[cells].mean(0)
            ydc, yvc = yd - yd.mean(), yv - yv.mean()
            lam, Q = np.linalg.eigh(Bc.T @ Bc)
            keep = lam > lam.max() * len(lam) * np.finfo(float).eps
            ud = (Q[:, keep].T @ (Bc.T @ ydc)) / np.sqrt(lam[keep])
            uv = (Q[:, keep].T @ (Bc.T @ yvc)) / np.sqrt(lam[keep])
            S = np.array([[ud @ ud, ud @ uv], [ud @ uv, uv @ uv]])
            yy, a_ = float(ydc @ ydc + yvc @ yvc), 1000 / sc[0]
            cand = [0., -1e7]
            w, V = np.linalg.eigh(S)
            if abs(V[0, 1]) > 1e-15 and a_ * V[1, 1] / V[0, 1] <= 0:
                cand.append(a_ * V[1, 1] / V[0, 1] * sc[1])
            best = min(float(np.sqrt(max(yy - v @ S @ v / (v @ v), 0.) / (2 * n)))
                       for v in (np.array([a_, g / sc[1]]) for g in cand))
            per[c][json.dumps(ref, sort_keys=True)] = best
    rows_out = []
    for c in cases:
        best = min(per[c], key=per[c].get)
        rows_out.append(dict(case=c, test_cells=int(len(data[c][1])), floor=per[c][best], floor_reference=json.loads(best),
                             scales=sc.tolist(), floors=per[c]))
        print({k: v for k, v in rows_out[-1].items() if k != 'floors'}, flush=True)
    write_merged(ROOT / 'runs' / f'sweep_{a.dataset}' / 'hcgp_lwr' / 'test_floor_lwr.json', rows_out)


def synthetic(a):
    from scipy.linalg import cholesky, solve_triangular
    shape, dt, dx = (90, 44), 10., 20.
    res = {}
    for ref in (dict(op='lwr1', lam=-5., cf=None, cb=None), dict(op='lwr2', lam=None, cf=20., cb=4.)):
        B, binfo = null_basis(shape, dt, dx, ref)
        G = prior_precision(B, shape, 8, 8)
        rng = np.random.default_rng(1)
        c_true = solve_triangular(cholesky(G), rng.standard_normal(G.shape[0]))
        u = B @ c_true
        u /= np.sqrt(np.mean(u ** 2))
        rho0, v0, gamma = .05, 15., -235.
        sr = .01
        truth = np.stack([1000 * (rho0 + sr * u), v0 + gamma * sr * u], 1)
        N = shape[0] * shape[1]
        cells = np.sort(rng.choice(N, int(.2 * N), replace=False))
        D = dict(shape=shape, dt=dt, dx=dx)
        R = Reference(D, ref, cells, truth[cells])
        pred, c = R.predict(G, 1e4, np.arange(N))
        A = operator(shape, dt, dx, ref)
        rest = np.setdiff1d(np.arange(N), cells)
        r = dict(null_dim=binfo['null_dim'], s_min_kept=binfo['s_min_kept'], s_max_dropped=binfo['s_max_dropped'],
                 Au_rel=float(np.linalg.norm(A @ (R.B @ c)) / (sp.linalg.norm(A) * np.linalg.norm(R.B @ c))),
                 density_rmse_unobserved=float(np.sqrt(np.mean((pred[rest, 0] - truth[rest, 0]) ** 2))),
                 density_rms=float(np.sqrt(np.mean((truth[rest, 0] - 1000 * rho0) ** 2))))
        r['passed'] = bool(r['Au_rel'] < 1e-10 and r['density_rmse_unobserved'] < .05 * r['density_rms'])
        res[ref['op']] = r
    print(json.dumps(res, indent=1))
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / 'synthetic_check_lwr.json').write_text(json.dumps(res, indent=1))
    if not all(r['passed'] for r in res.values()):
        raise SystemExit('LWR synthetic check FAILED')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['synthetic', 'sweep', 'floor'])
    ap.add_argument('--dataset', default='mitra_t4')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    {'synthetic': synthetic, 'sweep': sweep, 'floor': null_space_floor}[a.action](a)


if __name__ == '__main__':
    main()
