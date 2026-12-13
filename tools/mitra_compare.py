import argparse
import json
from pathlib import Path

import numpy as np

from hcgp_lwr import lwr_joint_rmse, scales
from hcgp_nullspace import RATES, arz_for, state_error, to_state
from revision_cases import load_case, sweep_cases

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('mitra_t3', 'mitra_t4', 'mitra_t8')


def prediction_paths(dataset, case, pegp_tag):
    sweep = ROOT / 'runs' / f'sweep_{dataset}'
    paths = {f'pegp_{m}': sweep / pegp_tag / f'pegp_{m}_{case}.npz' for m in ('lwr', 'arz')}
    paths.update(hcgp=sweep / 'hcgp' / f'hcgp_{case}.npz',
                 hcgp_lwr=sweep / 'hcgp_lwr' / f'hcgp_lwr_{case}.npz')
    return paths


def joint_rmse(arz, truth, pred, cells):
    y = to_state(arz, truth.reshape(-1, 2)[cells])
    return float(np.sqrt(np.mean((to_state(arz, pred.reshape(-1, 2)[cells]) - y) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--pegp-tag', default='pegp_final')
    ap.add_argument('--metric', choices=['arz', 'lwr'], default='arz')
    ap.add_argument('--out')
    a = ap.parse_args()
    a.out = a.out or str(ROOT / 'results' / 'mitra' / f'floor_comparison_{a.metric}.md')
    arz = arz_for(dict(rho0_veh_km=None, tau=None))
    lines, table = [f'# Test error in the null-space-floor metric ({a.metric.upper()}: ' + ('joint RMSE of W / s_ref)' if a.metric == 'arz'
                    else 'joint RMSE of rho and v, each divided by the dataset-wide std of the truth)'), '',
                    'floor = smallest joint RMSE on the same test cells of any state with A z = 0 ('
                    + ('hcgp_nullspace.py floor).' if a.metric == 'arz' else 'hcgp_lwr.py floor).'),
                    'Mean ± sd over seeds; below = cases (seeds) below the floor.', ''], []
    for ds in a.datasets.split(','):
        floor_file = ('hcgp/test_floor.json' if a.metric == 'arz' else 'hcgp_lwr/test_floor_lwr.json')
        floors = {r['case']: r for r in json.loads((ROOT / 'runs' / f'sweep_{ds}' / floor_file).read_text())}
        sc = scales(ds) if a.metric == 'lwr' else None
        lines += [f'## {ds}', '', '| rate | floor | method | joint RMSE | below floor |', '|---|---|---|---|---|']
        for r in RATES:
            cases = sweep_cases(ds, r)
            per = {}
            for c in cases:
                _, truth, _, heldout, _, _ = load_case(ds, c)
                cells = np.flatnonzero((heldout & np.isfinite(truth[..., 1])).ravel())
                for m, p in prediction_paths(ds, c, a.pegp_tag).items():
                    if p.exists():
                        pred = np.load(p)['prediction']
                        if a.metric == 'arz' and m == 'hcgp':
                            cfg = json.loads(p.with_suffix('.json').read_text())['cfg']
                            err = state_error(arz_for(cfg), np.load(p)['z'], truth, cells)
                        else:
                            err = joint_rmse(arz, truth, pred, cells) if a.metric == 'arz' else lwr_joint_rmse(truth, pred, cells, sc)
                        per.setdefault(m, []).append((err, floors[c]['floor']))
            f = [floors[c]['floor'] for c in cases]
            fl = f'{np.mean(f):.4f} ± {np.std(f, ddof=1):.4f}'
            for m, v in sorted(per.items(), key=lambda kv: np.mean([e for e, _ in kv[1]])):
                e = np.array(v)
                lines.append(f'| {r}% | {fl} | {m} | {e[:, 0].mean():.4f} ± {e[:, 0].std(ddof=1):.4f} | '
                             f'{int((e[:, 0] < e[:, 1]).sum())}/{len(e)} |')
                table.append(dict(dataset=ds, rate=r, method=m, joint_rmse=e[:, 0].tolist(), floor=e[:, 1].tolist()))
        lines.append('')
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    out.with_suffix('.json').write_text(json.dumps(table, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
