import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/uq_highd/metrics'
FIELDS = ('density', 'speed')
LEVELS = (.5, .8, .9, .95, .99)
RATES = (10, 20, 30, 40, 50)


def metrics(mean, sd, truth, test):
    out = {}
    for k, f in enumerate(FIELDS):
        use = test & np.isfinite(truth[..., k])
        finite = np.isfinite(sd[..., k]) & (sd[..., k] > 0)
        n_undefined = int((use & ~finite).sum())
        if n_undefined and not (f == 'density' and np.all(mean[..., k][use & ~finite] == 0)):
            raise ValueError(f'{f}: nonfinite or nonpositive predictive sd on test cells')
        use = use & finite
        y, m, s = truth[..., k][use], mean[..., k][use], sd[..., k][use]
        err = np.abs(m - y)
        z = err / s
        res = dict(n=int(use.sum()), n_excluded_undefined_sd=n_undefined, mae=float(err.mean()), mean_sd=float(s.mean()))
        for q in LEVELS:
            zq = norm.ppf(.5 + q / 2)
            res[f'picp_{q}'] = float((z <= zq).mean())
            res[f'mpiw_{q}'] = float(2 * zq * s.mean())
        res['nll'] = float(np.mean(.5 * np.log(2 * math.pi * s ** 2) + .5 * z ** 2))
        u = (y - m) / s
        res['crps'] = float(np.mean(s * (u * (2 * norm.cdf(u) - 1) + 2 * norm.pdf(u) - 1 / math.sqrt(math.pi))))
        if f == 'speed':
            bins = np.empty(len(s), int)
            bins[np.argsort(s, kind='stable')] = np.arange(len(s)) * 5 // len(s)
            res['abs_error_by_sd_quintile'] = [float(err[bins == b].mean()) for b in range(5)]
        out[f] = res
    return out


def run_pegp(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pegp_uq import moments_on_grid, rebuild
    from revision_cases import score
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for method in ('lwr', 'arz'):
        for rate in RATES:
            for seed in range(5):
                model, meta, coords, truth, heldout, dt, dx = rebuild(method, rate, seed, 'highd_20m10s')
                mean, lat_sd, obs_sd = moments_on_grid(model, coords)
                s = score(truth, mean, heldout)
                for f in FIELDS:
                    if not np.isclose(s[f]['mae'], meta['scores'][f]['mae'], rtol=1e-9, atol=0):
                        raise ValueError(f'{method} {rate} s{seed}: rebuilt model does not reproduce the saved scores')
                res = dict(method=f'pegp_{method}', dataset='highd_20m10s', rate=rate, seed=seed,
                           source='saved refit, main-table configuration (kernel_diagnostics/full_model)',
                           observation=metrics(mean, obs_sd, truth, heldout),
                           latent=metrics(mean, lat_sd, truth, heldout))
                (out / f'pegp_{method}_rate{rate}_seed{seed}.json').write_text(json.dumps(res, indent=1))
                fields = out.parent / 'fields'
                fields.mkdir(exist_ok=True)
                np.savez_compressed(fields / f'pegp_{method}_rate{rate}_seed{seed}.npz', mean=mean, sd=obs_sd,
                                    latent_sd=lat_sd, heldout=heldout)
                o = res['observation']
                print(f'pegp_{method} {rate:2d}% s{seed}  PICP95 rho {o["density"]["picp_0.95"]:.3f} '
                      f'u {o["speed"]["picp_0.95"]:.3f}  MPIW95 rho {o["density"]["mpiw_0.95"]:.2f} '
                      f'u {o["speed"]["mpiw_0.95"]:.3f}', flush=True)


def run_strata(a):
    from revision_cases import load_case
    out = Path(a.out)
    fields = out.parent / 'fields'
    truth = load_case('highd_20m10s', '10')[1]
    edges = np.nanquantile(truth[..., 0], [.2, .4, .6, .8])
    group = np.digitize(truth[..., 0], edges)
    z95 = norm.ppf(.975)
    rows = {}
    for p in sorted(fields.glob('*_rate*_seed*.npz')):
        method, rate, _ = p.stem.rsplit('_rate', 1)[0], *map(int, p.stem.rsplit('_rate', 1)[1].split('_seed'))
        with np.load(p) as z:
            mean, sd, test = z['mean'], z['sd'], z['heldout']
        res = {}
        for k, f in enumerate(FIELDS):
            res[f] = []
            for g in range(5):
                use = test & (group == g) & np.isfinite(truth[..., k]) & np.isfinite(sd[..., k]) & (sd[..., k] > 0)
                e = mean[..., k][use] - truth[..., k][use]
                s = sd[..., k][use]
                rmse = float(np.sqrt(np.mean(e ** 2)))
                res[f].append(dict(n=int(use.sum()),
                                   picp95=float((np.abs(e) <= z95 * s).mean()), rmse=rmse, mean_sd=float(s.mean()),
                                   rmse_over_sd=rmse / float(s.mean())))
        rows.setdefault((method, rate), []).append(res)
    bins = [f'{lo:.0f}-{hi:.0f}' for lo, hi in zip([np.nanmin(truth[..., 0]), *edges], [*edges, np.nanmax(truth[..., 0])])]
    summary = dict(density_bin_edges_veh_km=edges.tolist(), bins=bins, results={})
    names = dict(pegp_lwr='PEGP-LWR', pegp_arz='PEGP-ARZ')
    lines = ['# Uncertainty by traffic density (HighD test cells, mean over probe seeds)', '',
             f'Groups by the TRUE density, fixed edges (grid quintiles): {", ".join(bins)} veh/km (G1 = lowest density). '
             'Observation-space predictive sd. '
             'PICP = empirical coverage of mu +- 1.96 sd; RMSE / sd > 1 = sd too small for the errors in that group.', '']
    for f, unit in (('speed', 'm/s'), ('density', 'veh/km')):
        for key, label, d in (('picp95', 'PICP 0.95', 3),
                              ('rmse', f'RMSE ({unit})', 3 if f == 'speed' else 2),
                              ('mean_sd', f'mean sd ({unit})', 3 if f == 'speed' else 2), ('rmse_over_sd', 'RMSE / mean sd', 2)):
            lines += [f'## {f}: {label}', '', '| method | rate | ' + ' | '.join(f'G{g + 1} ({bins[g]})' for g in range(5)) + ' |',
                      '|---|---|' + '---|' * 5]
            for m in ('pegp_lwr', 'pegp_arz'):
                for rate in RATES:
                    rs = rows.get((m, rate))
                    if not rs:
                        continue
                    v = np.array([[r[f][g][key] for g in range(5)] for r in rs])
                    lines.append(f'| {names[m]} | {rate}% | ' + ' | '.join(f'{x:.{d}f}' for x in v.mean(0)) + ' |')
                    summary['results'].setdefault(f'{m}_rate{rate}', {}).setdefault(f, {})[key] = dict(
                        mean=v.mean(0).tolist(), sd=v.std(0, ddof=1).tolist() if len(v) > 1 else None, seeds=len(v))
            lines.append('')
    (out.parent / 'table_uq_by_density.md').write_text('\n'.join(lines) + '\n')
    (out.parent / 'uq_by_density.json').write_text(json.dumps(summary, indent=1))
    print(out.parent / 'table_uq_by_density.md')


def run_table(a):
    out = Path(a.out)
    rows = {}
    for p in sorted(out.glob('*_rate*_seed*.json')):
        r = json.loads(p.read_text())
        rows.setdefault((r['method'], r['rate']), []).append(r['observation'])
    names = dict(pegp_lwr='PEGP-LWR', pegp_arz='PEGP-ARZ')
    cols = [('PICP 0.95', 'picp_0.95', 3), ('PICP 0.90', 'picp_0.9', 3), ('MPIW 0.95', 'mpiw_0.95', 2),
            ('NLL', 'nll', 3), ('CRPS', 'crps', 3)]
    lines = ['# Predictive-uncertainty quality, HighD test cells (mean +- sd over probe seeds)', '',
             'Observation-space Gaussian predictive distribution; intervals mu +- z sigma. MPIW in veh/km (density) and '
             'm/s (speed).', '']
    for f, unit in (('speed', 'm/s'), ('density', 'veh/km')):
        lines += [f'## {f} ({unit})', '', '| method | rate | n seeds | ' + ' | '.join(c for c, _, _ in cols) + ' |',
                  '|---|---|---|' + '---|' * len(cols)]
        for m in ('pegp_lwr', 'pegp_arz'):
            for rate in RATES:
                rs = rows.get((m, rate))
                if not rs:
                    continue
                cells = []
                for _, key, d in cols:
                    v = np.array([x[f][key] for x in rs])
                    cells.append(f'{v.mean():.{d}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{d}f}')
                lines.append(f'| {names[m]} | {rate}% | {len(rs)} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['## mean |error| by sigma quintile (lowest -> highest sigma), mean +- sd over probe seeds', '']
    for f in ('speed',):
        lines += [f'### {f}', '', '| method | rate | Q1 | Q2 | Q3 | Q4 | Q5 |', '|---|---|---|---|---|---|---|']
        for m in ('pegp_lwr', 'pegp_arz'):
            for rate in RATES:
                rs = rows.get((m, rate))
                if rs:
                    q = np.array([x[f]['abs_error_by_sd_quintile'] for x in rs])
                    sd = q.std(0, ddof=1) if len(q) > 1 else np.zeros(q.shape[1])
                    lines.append(f'| {names[m]} | {rate}% | ' + ' | '.join(f'{v:.3f} ± {e:.3f}' for v, e in zip(q.mean(0), sd)) + ' |')
        lines.append('')
    (out.parent / 'table_uq_metrics.md').write_text('\n'.join(lines) + '\n')
    print(out.parent / 'table_uq_metrics.md')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['pegp', 'table', 'strata'])
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    dict(pegp=run_pegp, table=run_table, strata=run_strata)[a.action](a)


if __name__ == '__main__':
    main()
