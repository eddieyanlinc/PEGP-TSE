import argparse
import csv
import hashlib
import json
import os
import stat
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla

from arz_nullspace import ARZ, operator, project, state, unstate

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'configs' / 'mitra_nullspace'
SEL = json.loads((CFG / 'selection.json').read_text())
PAR_PATH = CFG / 'arz_parameters.json'
EDIE = ROOT / 'data' / 'mitra_edie'
OUT = ROOT / 'results' / 'mitra_nullspace'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def field(c, lane, grid, variant=''):
    d = EDIE / c / f'lane{lane}' / (grid + variant)
    meta = json.loads((d / 'meta.json').read_text())
    return dict(dir=d, meta=meta, rho=np.load(d / 'full_density.npy') / 1000, v=np.load(d / 'full_speed.npy'),
                valid=np.load(d / 'valid_mask.npy'), dt=meta['dt_s'], dx=meta['dx_m'])


def calibrate(force=False):
    if PAR_PATH.exists() and not force:
        print('parameters exist:', PAR_PATH); return json.loads(PAR_PATH.read_text())
    proto = SEL['physical_parameter_protocol']
    lane, grid = SEL['primary_lane'], SEL['grids']['primary']
    rho, v, w, used = [], [], [], {}
    for c in SEL['campaigns']:
        f = field(c, lane, grid)
        m = f['valid'] & np.isfinite(f['v'])
        rho.append(f['rho'][m]); v.append(f['v'][m]); w.append(np.full(m.sum(), 1 / (len(SEL['campaigns']) * m.sum())))
        used[c] = dict(cells=int(m.sum()), density_sha256=sha(f['dir'] / 'full_density.npy'), speed_sha256=sha(f['dir'] / 'full_speed.npy'))
    rho, v, w = map(np.concatenate, (rho, v, w))
    rho0, v0 = float(w @ rho), float(w @ v)
    c1 = float((w * (rho - rho0)) @ (v - v0) / ((w * (rho - rho0)) @ (rho - rho0)))
    c0 = v0 - c1 * rho0
    alpha = proto['alpha']
    kappa = c1 / (alpha * rho0)
    arz = ARZ(c0=c0, c1=c1, kappa=kappa, tau=proto['tau_s'], rho0=rho0, alpha=alpha, s_ref=proto['s_ref_mps'])
    desc = arz.describe()
    assert abs(arz.v0 - v0) < 1e-12 and abs(arz.beta - proto['beta']) < 1e-12
    if desc['issues']:
        raise RuntimeError(f'inadmissible calibration: {desc["issues"]}')
    out = dict(selection_sha256=sha(CFG / 'selection.json'),
               protocol=proto, calibration_data=dict(lane=lane, grid=grid, weights='each campaign total weight 1/3', fields=used),
               units='SI: rho veh/m, v m/s, kappa m^3/(veh^2 s) (P in m/s), c1 m^2/(veh s), tau s',
               parameters=desc,
               fit=dict(weighted_rmse_mps=float(np.sqrt(w @ (v - c0 - c1 * rho) ** 2)), cells=int(len(rho))))
    PAR_PATH.write_text(json.dumps(out, indent=1))
    os.chmod(PAR_PATH, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(desc, indent=1))
    return out


def frozen_arz(**override):
    p = json.loads(PAR_PATH.read_text())['parameters']
    kw = dict(c0=p['c0'], c1=p['c1'], kappa=p['kappa'], tau=p['tau'], rho0=p['rho0'], alpha=p['alpha'], s_ref=p['s_ref'])
    kw.update(override)
    if 'rho0' in override:
        kw['alpha'] = None
    return ARZ(**kw)


def run_projection(rho, v, mask, dt, dx, arz, stencil, save=None):
    L, info = operator(mask, dt, dx, arz, stencil)
    A = (dt * arz.s_ref) * L
    y = state(rho, v, mask, arz)
    z, r, diag = project(A, y)
    W, Wp = unstate(y, mask, arz), unstate(z, mask, arz)
    rho_p, v_p = arz.from_W(Wp[0], Wp[1])
    admissible = mask & np.isfinite(rho_p)
    phys_ok = admissible & (v_p >= 0)
    res_before = L @ np.concatenate([W[0][mask], W[1][mask]])
    res_after = L @ np.concatenate([Wp[0][mask], Wp[1][mask]])
    rms = lambda a: float(np.sqrt(np.mean(a ** 2))) if a.size else float('nan')
    row = dict(N=info['N'], M=info['M'], constrained_fraction=info['constrained_fraction'],
               joint_rmse_floor_est=diag['floor'], joint_rmse_lower_certificate=diag['certificate'],
               floor_over_state_rms=diag['floor'] / diag['y_rms'] if diag['y_rms'] > 1e-12 else float('nan'),
               speed_rmse_mps=rms((v_p - v)[phys_ok]), density_rmse_veh_km=rms(1000 * (rho_p - rho)[phys_ok]),
               projection_admissible_pct=100 * float(admissible[mask].mean()), projection_physical_pct=100 * float(phys_ok[mask].mean()),
               negative_projected_speed_cells=int((mask & (v_p < 0)).sum()), inadmissible_pressure_cells=int((mask & ~np.isfinite(rho_p)).sum()),
               pde_residual_rms_before=rms(res_before), pde_residual_rms_after=rms(res_after),
               **{k: diag[k] for k in ('Az_rel_fro', 'Az_over_Ay', 'orthogonality', 'floor_vs_cert_rel', 'istop', 'itn', 'normar', 'conda', 'accepted')})
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        np.save(save / 'state_true_w.npy', W); np.save(save / 'state_projected_w.npy', Wp)
        np.save(save / 'projection_error_w.npy', W - Wp)
        np.save(save / 'projected_speed.npy', np.where(mask, v_p, np.nan))
        np.save(save / 'projected_density.npy', np.where(admissible, 1000 * rho_p, np.nan))
        np.save(save / 'valid_mask.npy', mask); np.save(save / 'projected_physical_valid.npy', phys_ok)
        np.save(save / 'constraint_centres.npy', info['centres'])
        for name, vec in (('linear_residual_before', res_before), ('linear_residual_after', res_after)):
            np.save(save / f'{name}.npy', vec.reshape(2, -1))
        (save / 'solver_diagnostics.json').write_text(json.dumps(diag, indent=1))
        (save / 'parameters.json').write_text(json.dumps(dict(arz.describe(), stencil=stencil, dt=dt, dx=dx), indent=1))
    return row


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def params_cols(arz):
    d = arz.describe()
    return {k: d[k] for k in ('rho0_veh_km', 'v0', 'tau', 'lambda1', 'lambda2', 'alpha', 'beta', 's_ref')}


GL = np.polynomial.legendre.leggauss
WAVELENGTHS = (1760., 880., 586.67)


def analytic_W(arz, modes, t, x):
    a, b = arz.ab
    C = np.array([[a, -b], [a, -b]])
    Lam = np.diag(arz.lambdas)
    t, x = np.broadcast_arrays(np.asarray(t, float), np.asarray(x, float))
    out = np.zeros((2,) + t.shape)
    tu, inv = np.unique(t, return_inverse=True)
    for k, amp in modes:
        Mk = C - 1j * k * Lam
        E = np.stack([sla.expm(Mk * ti) @ amp for ti in tu])
        val = E[inv.reshape(t.shape)] * np.exp(1j * k * x)[..., None]
        out += np.moveaxis(val.real, -1, 0)
    return out


def synthetic_modes(arz, seed=7):
    rng = np.random.default_rng(seed)
    modes = [(2 * np.pi / L, rng.normal(size=2) + 1j * rng.normal(size=2)) for L in WAVELENGTHS]
    (X0, X1), (T0, T1) = SEL['domain']['x_long_m'], SEL['domain']['t_s']
    t, x = np.meshgrid(np.linspace(T0, T1, 181), np.linspace(X0, X1, 177), indexing='ij')
    W = analytic_W(arz, modes, t, x)
    scale = .3 * min(arz.P(arz.rho0), arz.v0) / np.abs(W).max()
    return [(k, a * scale) for k, a in modes], dict(wavelengths_m=list(WAVELENGTHS), seed=seed, amplitude_scale=float(scale),
                                                    max_abs_W_mps=float(.3 * min(arz.P(arz.rho0), arz.v0)))


def cell_quadrature(t_edges, x_edges, n):
    g, wq = GL(n)
    dt, dx = np.diff(t_edges)[0], np.diff(x_edges)[0]
    tc, xc = .5 * (t_edges[1:] + t_edges[:-1]), .5 * (x_edges[1:] + x_edges[:-1])
    tq = tc[:, None] + .5 * dt * g[None, :]
    xq = xc[:, None] + .5 * dx * g[None, :]
    T = tq[:, None, :, None]; X = xq[None, :, None, :]
    Wt = (wq[:, None] * wq[None, :]) / 4
    return T, X, Wt


def synthetic_fields(arz, modes, grid, nq=8):
    dx, dt = SEL['grids']['all'][grid]
    (X0, X1), (T0, T1) = SEL['domain']['x_long_m'], SEL['domain']['t_s']
    te, xe = np.arange(T0, T1 + dt / 2, dt), np.arange(X0, X1 + dx / 2, dx)
    tc, xc = .5 * (te[1:] + te[:-1]), .5 * (xe[1:] + xe[:-1])
    sampled = analytic_W(arz, modes, tc[:, None], xc[None, :])
    out = dict(dt=dt, dx=dx, sampled=sampled)
    for n in (nq - 2, nq):
        T, X, Wt = cell_quadrature(te, xe, n)
        Wq = analytic_W(arz, modes, T, X)
        rho_q, v_q = arz.from_W(Wq[0], Wq[1])
        rbar = (rho_q * Wt).sum((-1, -2)); qbar = (rho_q * v_q * Wt).sum((-1, -2))
        out[f'avg{n}'] = (Wq * Wt).sum((-1, -2))
        out[f'edie{n}'] = np.stack(arz.to_W(rbar, qbar / rbar))
    out['quadrature_change'] = float(max(np.abs(out[f'avg{nq}'] - out[f'avg{nq - 2}']).max(),
                                         np.abs(out[f'edie{nq}'] - out[f'edie{nq - 2}']).max()))
    out['cell_average'], out['edie_aggregate'] = out[f'avg{nq}'], out[f'edie{nq}']
    return out


def project_W(W, mask, dt, dx, arz, stencil):
    rho, v = arz.from_W(W[0], W[1])
    return run_projection(rho, v, mask, dt, dx, arz, stencil)


def stage_synthetic():
    arz = frozen_arz()
    (OUT / 'synthetic').mkdir(parents=True, exist_ok=True)
    rows = []
    f = field('T4', SEL['primary_lane'], SEL['grids']['primary'])
    win = (slice(30, 60), slice(10, 40))
    mask = f['valid'][win] & np.isfinite(f['v'][win])
    disc = {}
    for stencil in ('central', 'box'):
        L, info = operator(mask, f['dt'], f['dx'], arz, stencil)
        A = (f['dt'] * arz.s_ref) * L
        Q = sla.null_space(A.toarray())
        rng = np.random.default_rng(11)
        y = state(f['rho'][win], f['v'][win], mask, arz)
        z, r, d = project(A, y)
        z0 = Q @ rng.normal(size=Q.shape[1]); mu0 = rng.normal(size=A.shape[0])
        z2, _, d2 = project(A, z0 + A.T @ mu0)
        u = Q @ rng.normal(size=Q.shape[1])
        disc[stencil] = dict(N=info['N'], M=info['M'], null_dim=int(Q.shape[1]), rank=int(A.shape[1] - Q.shape[1]),
                             max_abs_vs_dense=float(np.abs(z - Q @ (Q.T @ y)).max()),
                             known_decomposition_max_err=float(np.abs(z2 - z0).max()),
                             known_floor_rel_err=float(abs(d2['floor'] - np.linalg.norm(A.T @ mu0) / np.sqrt(len(z0))) / d2['floor']),
                             pythagoras_rel_err=float(abs(np.sum((y - u) ** 2) - np.sum((y - z) ** 2) - np.sum((z - u) ** 2)) / np.sum((y - u) ** 2)),
                             idempotence_max=float(np.abs(project(A, z)[0] - z).max()), accepted=d['accepted'])
    disc['passed'] = all(v['max_abs_vs_dense'] < 1e-8 and v['known_decomposition_max_err'] < 1e-7 and v['accepted']
                         for k, v in disc.items() if isinstance(v, dict))
    modes, mdesc = synthetic_modes(arz)
    pts = np.random.default_rng(3).uniform([0, -460], [900, 420], size=(20, 2))
    h = 1e-3
    def LW(t, x):
        a, b = arz.ab; l1, l2 = arz.lambdas
        Wt_ = (analytic_W(arz, modes, t + h, x) - analytic_W(arz, modes, t - h, x)) / (2 * h)
        Wx_ = (analytic_W(arz, modes, t, x + h) - analytic_W(arz, modes, t, x - h)) / (2 * h)
        W_ = analytic_W(arz, modes, t, x)
        return np.array([Wt_[0] + l1 * Wx_[0] - a * W_[0] + b * W_[1], Wt_[1] + l2 * Wx_[1] - a * W_[0] + b * W_[1]])
    pde_check = float(np.abs(LW(pts[:, 0], pts[:, 1])).max() / np.abs(analytic_W(arz, modes, pts[:, 0], pts[:, 1])).max())
    l1, l2 = arz.lambdas
    res_table = {g: {f'{L:.0f}m': dict(cells_per_wavelength=L / dx, steps_per_period_lambda1=L / abs(l1) / dt,
                                       steps_per_period_lambda2=L / abs(l2) / dt) for L in WAVELENGTHS}
                 for g, (dx, dt) in SEL['grids']['all'].items()}
    cont = dict(modes=mdesc, analytic_pde_rel_residual_fd=pde_check, resolution=res_table)
    for grid in SEL['grids']['all']:
        s = synthetic_fields(arz, modes, grid)
        cont[f'quadrature_change_{grid}'] = s['quadrature_change']
        full = np.ones(s['sampled'].shape[1:], dtype=bool)
        stencils = ('central', 'box') if grid == SEL['grids']['primary'] else ('central',)
        for kind in ('sampled', 'cell_average', 'edie_aggregate'):
            for stencil in stencils:
                r = project_W(s[kind], full, s['dt'], s['dx'], arz, stencil)
                rows.append(dict(scenario='synthetic_linear', synthetic_type=kind, mask='full', grid=grid, stencil=stencil,
                                 reference_protocol='fixed', **params_cols(arz), **r))
        if grid == SEL['grids']['primary']:
            for c in SEL['campaigns']:
                fm = field(c, SEL['primary_lane'], grid)
                m = fm['valid'] & np.isfinite(fm['v'])
                for kind in ('sampled', 'edie_aggregate'):
                    r = project_W(s[kind], m, s['dt'], s['dx'], arz, 'central')
                    rows.append(dict(scenario='synthetic_linear', synthetic_type=kind, mask=f'{c}_lane4', grid=grid,
                                     stencil='central', reference_protocol='fixed', **params_cols(arz), **r))
        print('synthetic', grid, 'done', flush=True)
    write_csv(OUT / 'synthetic' / 'synthetic_metrics.csv', rows)
    (OUT / 'synthetic' / 'controls.json').write_text(json.dumps(dict(discrete=disc, continuous=cont), indent=1))
    print(json.dumps(dict(discrete=disc, continuous=cont), indent=1))
    return disc['passed'] and all(r['accepted'] for r in rows)


def real_jobs():
    lane = SEL['primary_lane']
    jobs = []
    for c in SEL['campaigns']:
        for g in SEL['grids']['all']:
            jobs.append((c, lane, g, '', 'central'))
    return jobs


def stage_fixed():
    arz = frozen_arz()
    rows = []
    for c, lane, grid, variant, stencil in real_jobs():
        f = field(c, lane, grid, variant)
        m = f['valid'] & np.isfinite(f['v'])
        tag = f'{c}_lane{lane}_{grid}{variant}_{stencil}_fixed'
        t0 = time.time()
        r = run_projection(f['rho'], f['v'], m, f['dt'], f['dx'], arz, stencil, save=OUT / 'projections' / tag)
        meta = f['meta']
        rows.append(dict(scenario=c, lane=lane, grid=grid, variant=variant.strip('_') or 'signed', stencil=stencil,
                         reference_protocol='fixed', parameter_id='frozen', synthetic_type='',
                         space_m=meta['domain']['x_long_m'][1] - meta['domain']['x_long_m'][0], time_s=meta['domain']['t_s'][1] - meta['domain']['t_s'][0],
                         valid_area_m_s=float(m.sum() * f['dt'] * f['dx']),
                         mean_speed_mps=float(np.nanmean(f['v'][m])), mean_density_veh_km=float(1000 * f['rho'][m].mean()),
                         speed_p10_mps=float(np.nanpercentile(f['v'][m], 10)), speed_p90_mps=float(np.nanpercentile(f['v'][m], 90)),
                         lane_change_intensity_mean=float(np.load(f['dir'] / 'lane_change_intensity.npy').mean()),
                         **params_cols(arz), **r, seconds=time.time() - t0,
                         data_sha256=meta['source']['stitched_sha256'][:16], config_sha256=sha(PAR_PATH)[:16]))
        print(tag, f"floor {r['joint_rmse_floor_est']:.4g} cert {r['joint_rmse_lower_certificate']:.4g} accepted {r['accepted']}", flush=True)
    write_csv(OUT / 'metrics.csv', rows)
    return all(r['accepted'] for r in rows)


def stage_reference_sweep(n=21):
    base = frozen_arz()
    lo, hi = -base.c1 / base.kappa, -base.c0 / base.c1
    cands = np.unique(np.r_[lo + (hi - lo) * np.linspace(.02, .98, n - 1), base.rho0])
    rows = []
    for c in SEL['campaigns']:
        f = field(c, SEL['primary_lane'], SEL['grids']['primary'])
        m = f['valid'] & np.isfinite(f['v'])
        for i, r0 in enumerate(cands):
            arz = frozen_arz(rho0=float(r0))
            row = dict(scenario=c, grid=SEL['grids']['primary'], stencil='central', parameter_id=i,
                       is_fixed_reference=bool(np.isclose(r0, base.rho0)), admissible=not arz.check(), **params_cols(arz))
            try:
                row.update(run_projection(f['rho'], f['v'], m, f['dt'], f['dx'], arz, 'central'))
            except Exception as e:
                row.update(error=f'{type(e).__name__}: {e}', accepted=False)
            rows.append(row)
        print('sweep', c, 'done', flush=True)
    write_csv(OUT / 'parameter_sweep.csv', rows)
    (OUT / 'reference_sweep_range.json').write_text(json.dumps(dict(
        admissible_open_interval_veh_km=[1000 * lo, 1000 * hi], rule='-1 < alpha(rho0) = c1/(kappa rho0) < 0 and v0 = V(rho0) > 0',
        candidates_veh_km=(1000 * cands).tolist(), fixed_reference_veh_km=1000 * base.rho0), indent=1))
    return rows


def stage_tau():
    rows = []
    for c in SEL['campaigns']:
        f = field(c, SEL['primary_lane'], SEL['grids']['primary'])
        m = f['valid'] & np.isfinite(f['v'])
        for tau in SEL['physical_parameter_protocol']['tau_sensitivity_s']:
            arz = frozen_arz(tau=tau)
            rows.append(dict(scenario=c, grid=SEL['grids']['primary'], stencil='central', **params_cols(arz),
                             **run_projection(f['rho'], f['v'], m, f['dt'], f['dx'], arz, 'central')))
        print('tau', c, 'done', flush=True)
    write_csv(OUT / 'tau_sensitivity.csv', rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['calibrate', 'synthetic', 'fixed', 'reference-sweep', 'tau'])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    diag_path = OUT / 'diagnostics.json'
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    if a.stage == 'calibrate':
        calibrate()
    elif a.stage == 'synthetic':
        diag['synthetic_passed'] = stage_synthetic()
    elif a.stage == 'fixed':
        diag['fixed_all_accepted'] = stage_fixed()
    elif a.stage == 'reference-sweep':
        rows = stage_reference_sweep()
        diag['sweep_all_accepted'] = all(r.get('accepted') for r in rows)
    elif a.stage == 'tau':
        if not (diag.get('synthetic_passed') and diag.get('fixed_all_accepted')):
            raise SystemExit('tau sensitivity runs only after the synthetic controls and the fixed stage passed validation')
        stage_tau()
    diag[f'{a.stage}_finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    diag_path.write_text(json.dumps(diag, indent=1))
