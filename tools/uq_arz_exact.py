import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pegp_uq import rebuild
from revision_cases import load_case

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/uq_highd'
RATES = (10, 20, 30, 40, 50)
CURVE = (.5, .8, .9, .95, .99)


def pressure_moments(model, coords):
    grid = torch.as_tensor(coords.reshape(-1, 2), dtype=torch.float64)
    mu, var = [], []
    with torch.no_grad():
        factors = model.inducing()
        for chunk in grid.split(2048):
            mean, cov, _ = model.moments(chunk, factors)
            w = mean * model.scale + model.center
            S = cov * model.scale[:, None] * model.scale + (model.log_noise_var.exp() * model.scale.square()).diag()
            mu.append((w[:, 0] - w[:, 1]).numpy())
            var.append((S[:, 0, 0] + S[:, 1, 1] - 2 * S[:, 0, 1]).numpy())
    shape = coords.shape[:-1]
    return np.concatenate(mu).reshape(shape), np.sqrt(np.concatenate(var)).reshape(shape)


def main():
    truth = load_case('highd_20m10s', '10')[1][..., 0]
    edges = np.nanquantile(truth, [.2, .4, .6, .8])
    group = np.digitize(truth, edges)
    rows = {}
    for rate in RATES:
        for seed in range(5):
            model, meta, coords, _, heldout, dt, dx = rebuild('arz', rate, seed, 'highd_20m10s')
            kappa = model.pressure_scale
            g = lambda p: np.sqrt(2 * np.clip(p, 0, None) / kappa)
            mu_p, s_p = pressure_moments(model, coords)
            rho_hat = g(mu_p)
            test = heldout & np.isfinite(truth)
            res = dict(n=int(test.sum()), n_mu_p_nonpositive=int((test & (mu_p <= 0)).sum()))
            for q in CURVE:
                z = norm.ppf(.5 + q / 2)
                lo, hi = g(mu_p - z * s_p), g(mu_p + z * s_p)
                with np.errstate(divide='ignore', invalid='ignore'):
                    half = z * s_p / (kappa * rho_hat)
                ok = test & np.isfinite(half)
                inside_exact = (truth >= lo) & (truth <= hi)
                inside_delta = np.abs(truth - rho_hat) <= half
                res[f'exact_picp_{q}'] = float(inside_exact[test].mean())
                res[f'delta_picp_{q}'] = float(inside_delta[ok].mean())
                res[f'exact_mpiw_{q}'] = float((hi - lo)[test].mean())
                res[f'delta_mpiw_{q}'] = float((2 * half)[ok].mean())
                if q == .95:
                    res['exact_picp95_by_group'] = [float(inside_exact[test & (group == k)].mean()) for k in range(5)]
                    res['delta_picp95_by_group'] = [float(inside_delta[ok & (group == k)].mean()) for k in range(5)]
                    res['exact_mpiw95_by_group'] = [float((hi - lo)[test & (group == k)].mean()) for k in range(5)]
                    res['delta_mpiw95_by_group'] = [float((2 * half)[ok & (group == k)].mean()) for k in range(5)]
            rows.setdefault(rate, []).append(res)
            print(f'arz {rate:2d}% s{seed}  PICP95 delta {res["delta_picp_0.95"]:.3f} exact {res["exact_picp_0.95"]:.3f}'
                  f'  MPIW95 delta {res["delta_mpiw_0.95"]:.2f} exact {res["exact_mpiw_0.95"]:.2f}', flush=True)
    bins = [f'{lo:.0f}-{hi:.0f}' for lo, hi in zip([np.nanmin(truth), *edges], [*edges, np.nanmax(truth)])]
    m = lambda rate, key: np.mean([r[key] for r in rows[rate]], 0)
    lines = ['# PEGP-ARZ density intervals: delta method vs exact transformed interval (HighD test cells)', '',
             'Exact = [g(mu_P - z s_P), g(mu_P + z s_P)], g(P) = sqrt(2 max(P,0)/kappa), P = w1 - w2 Gaussian incl. noise '
             '(no linearization). Delta = rho_hat +- z s_P / (kappa rho_hat). Mean over 5 seeds; MPIW in veh/km.', '',
             '| rate | PICP50 delta / exact | PICP90 delta / exact | PICP95 delta / exact | PICP99 delta / exact | '
             'MPIW95 delta / exact |', '|---|---|---|---|---|---|']
    for rate in RATES:
        lines.append(f'| {rate}% | ' + ' | '.join(f'{m(rate, f"delta_picp_{q}"):.3f} / {m(rate, f"exact_picp_{q}"):.3f}'
                                                 for q in (.5, .9, .95, .99))
                     + f' | {m(rate, "delta_mpiw_0.95"):.2f} / {m(rate, "exact_mpiw_0.95"):.2f} |')
    lines += ['', f'## PICP 0.95 by true-density group (delta / exact); groups {", ".join(bins)} veh/km', '',
              '| rate | ' + ' | '.join(f'G{k + 1}' for k in range(5)) + ' |', '|---|' + '---|' * 5]
    for rate in RATES:
        d, e = m(rate, 'delta_picp95_by_group'), m(rate, 'exact_picp95_by_group')
        lines.append(f'| {rate}% | ' + ' | '.join(f'{a:.3f} / {b:.3f}' for a, b in zip(d, e)) + ' |')
    lines += ['', '## MPIW 0.95 by true-density group (delta / exact), veh/km', '',
              '| rate | ' + ' | '.join(f'G{k + 1}' for k in range(5)) + ' |', '|---|' + '---|' * 5]
    for rate in RATES:
        d, e = m(rate, 'delta_mpiw95_by_group'), m(rate, 'exact_mpiw95_by_group')
        lines.append(f'| {rate}% | ' + ' | '.join(f'{a:.1f} / {b:.1f}' for a, b in zip(d, e)) + ' |')
    (OUT / 'table_arz_density_delta_vs_exact.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'arz_density_delta_vs_exact.json').write_text(json.dumps({str(k): v for k, v in rows.items()}, indent=1))
    print(OUT / 'table_arz_density_delta_vs_exact.md')


if __name__ == '__main__':
    main()
