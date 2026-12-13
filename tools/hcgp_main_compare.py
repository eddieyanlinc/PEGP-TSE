import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from arz_nullspace import ARZ
from hcgp_lwr import lwr_joint_rmse, scales
from hcgp_nullspace import state_error, to_state
from revision_cases import load_case, sweep_cases

ROOT = Path(__file__).resolve().parents[1]
RATES = (10, 20, 30, 40, 50)
HIGHD = ROOT / 'runs' / 'sweep_highd_20m10s' / 'pegp_final'
NG_FINAL = {r: ROOT / 'runs' / 'sweep_ngsim_20m10s' / 'pegp_final' for r in RATES}
METRICS = [('speed', 'mae'), ('speed', 'rmse'), ('density', 'mae'), ('density', 'rmse')]
PAIRS = (('PEGP-ARZ', 'HC-GP-ARZ'), ('PEGP-LWR', 'HC-GP-LWR'))


def paths(ds, rate, case):
    peg = HIGHD if ds == 'highd_20m10s' else NG_FINAL[rate]
    sw = ROOT / 'runs' / f'sweep_{ds}'
    return {'PEGP-ARZ': peg / f'pegp_arz_{case}', 'HC-GP-ARZ': sw / 'hcgp' / f'hcgp_{case}',
            'PEGP-LWR': peg / f'pegp_lwr_{case}', 'HC-GP-LWR': sw / 'hcgp_lwr' / f'hcgp_lwr_{case}'}


def test_scores(p):
    d = json.loads(p.with_suffix('.json').read_text())
    s = d['scores']
    return [s[f][m] for f, m in METRICS]


def arz_of(ds, cfg=None):
    p = json.loads((ROOT / 'configs' / 'hcgp_arz' / f'{ds}.json').read_text())['parameters']
    kw = dict(c0=p['c0'], c1=p['c1'], kappa=p['kappa'], tau=p['tau'], rho0=p['rho0'], alpha=p['alpha'], s_ref=p['s_ref'])
    if cfg and cfg.get('tau') is not None:
        kw['tau'] = cfg['tau']
    if cfg and cfg.get('rho0_veh_km') is not None:
        kw.update(rho0=cfg['rho0_veh_km'] / 1000, alpha=None)
    return ARZ(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='highd_20m10s,ngsim_20m10s')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'hcgp_main'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ds in a.datasets.split(','):
        arz, sc = arz_of(ds), scales(ds)
        sw = ROOT / 'runs' / f'sweep_{ds}'
        floors = lambda f: (defaultdict(lambda: float('nan'), {r['case']: r['floor'] for r in json.loads(f.read_text())})
                            if f.exists() else defaultdict(lambda: float('nan')))
        fa = floors(sw / 'hcgp' / 'test_floor.json')
        fl = floors(sw / 'hcgp_lwr' / 'test_floor_lwr.json')
        lines = [f'# {ds}: hard-constrained (null-space) GP vs PEGP with the same operator family', '',
                 'Test MAE / RMSE, mean over probe seeds 0-4 (speed m/s, density veh/km). PEGP = main-table results.', '',
                 '| rate | method | speed MAE | speed RMSE | density MAE | density RMSE |', '|---|---|---|---|---|---|']
        h2h = {p: [0, 0] for p in PAIRS}
        floor_lines = ['', '## Joint RMSE in the floor metrics, mean ± sd (seeds below the floor)', '',
                       '| rate | ARZ floor | PEGP-ARZ | HC-GP-ARZ | LWR floor | PEGP-LWR | HC-GP-LWR |', '|---|---|---|---|---|---|---|']
        rows = []
        for r in RATES:
            cases = sweep_cases(ds, r)
            means, fe = {}, {}
            for m in paths(ds, r, cases[0]):
                ps = [paths(ds, r, c)[m] for c in cases]
                if all(p.with_suffix('.json').exists() for p in ps):
                    means[m] = np.mean([test_scores(p) for p in ps], 0)
                    lines.append(f'| {r}% | {m} | ' + ' | '.join(f'{v:.3f}' for v in means[m]) + ' |')
            for x, y in PAIRS:
                if x in means and y in means:
                    h2h[(x, y)][0] += int((means[x] < means[y]).sum())
                    h2h[(x, y)][1] += 4
            for c in cases:
                _, truth, _, heldout, _, _ = load_case(ds, c)
                cells = np.flatnonzero((heldout & np.isfinite(truth[..., 1])).ravel())
                y = to_state(arz, truth.reshape(-1, 2)[cells])
                for m, p in paths(ds, r, c).items():
                    if not p.with_suffix('.npz').exists():
                        continue
                    pred = np.load(p.with_suffix('.npz'))['prediction']
                    if m == 'HC-GP-ARZ':
                        cfg = json.loads(p.with_suffix('.json').read_text())['cfg']
                        ea = state_error(arz_of(ds, cfg), np.load(p.with_suffix('.npz'))['z'], truth, cells)
                    else:
                        ea = float(np.sqrt(np.mean((to_state(arz, pred.reshape(-1, 2)[cells]) - y) ** 2)))
                    el = lwr_joint_rmse(truth, pred, cells, sc)
                    fe.setdefault(m, []).append((ea, fa[c], el, fl[c]))
            ms = lambda v: f'{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}'
            cell = lambda m, k: (f'{ms([v[k] for v in fe[m]])} ({sum(v[k] < v[k + 1] for v in fe[m])}/{len(fe[m])})'
                                 if m in fe else '-')
            floor_lines.append(f'| {r}% | {ms([fa[c] for c in cases])} | {cell("PEGP-ARZ", 0)} | {cell("HC-GP-ARZ", 0)} | '
                               f'{ms([fl[c] for c in cases])} | {cell("PEGP-LWR", 2)} | {cell("HC-GP-LWR", 2)} |')
            rows.append(dict(rate=r, means={m: v.tolist() for m, v in means.items()},
                             floor_metric={m: v for m, v in fe.items()}))
        lines += ['', '## Head to head (rate x metric, seed means)', '']
        lines += [f'- {x} better than {y}: {w}/{n}' for (x, y), (w, n) in h2h.items()]
        text = '\n'.join(lines + floor_lines) + '\n'
        (out / f'{ds}.md').write_text(text)
        print(text)
        summary[ds] = dict(rows=rows, head_to_head={f'{x} vs {y}': v for (x, y), v in h2h.items()})
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
