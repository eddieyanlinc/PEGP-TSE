import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if 'HCGP_ARZ_PARAMS' not in os.environ:
    raise SystemExit('set HCGP_ARZ_PARAMS to the dataset\'s reference ARZ parameters (configs/hcgp_arz/<dataset>.json)')

import hcgp_lwr as L
import hcgp_nullspace as A

ROOT = Path(__file__).resolve().parents[1]


def detector_folds(D):
    cols = np.unique(np.nonzero(D['seen'])[1])
    space = np.nonzero(D['seen'])[1]
    folds = [space == c for c in cols]
    if any(not f.any() or f.all() for f in folds):
        raise ValueError('empty validation or training set')
    return cols, folds


def _rows(results_by_fold, spread):
    out = []
    for cfg, vals in results_by_fold:
        val = {f: {m: float(np.mean([v[f][m] for v in vals])) for m in ('mae', 'rmse')} for f in vals[0]}
        out.append(dict(cfg=cfg, val=val, val_folds=vals,
                        criterion=val['density']['rmse'] / spread[0] + val['speed']['rmse'] / spread[1]))
    return out


def arz_job(dataset, case, ref_cfg, grid):
    D = A.case_data(dataset, case)
    _, folds = detector_folds(D)
    refs = [A.Reference(D, ref_cfg, D['cells'][~f], D['vals'][~f]) for f in folds]
    res = []
    for lt, lx in itertools.product(grid['len_t'], grid['len_x']):
        G = A.prior_precision(refs[0].B, D['shape'], lt, lx)
        for snr in grid['snr']:
            vals = []
            for R, f in zip(refs, folds):
                pred, _, _ = R.predict(G, snr, D['cells'][f])
                vals.append(A.val_scores(D['vals'][f], pred))
            res.append((dict(ref_cfg, len_t=lt, len_x=lx, snr=snr), vals))
    return res


def lwr_job(dataset, case, ref):
    D = A.case_data(dataset, case)
    _, folds = detector_folds(D)
    refs = [L.Reference(D, ref, D['cells'][~f], D['vals'][~f]) for f in folds]
    res = []
    for lt, lx in itertools.product(L.KERNEL['len_t'], L.KERNEL['len_x']):
        G = L.prior_precision(refs[0].B, D['shape'], lt, lx)
        for snr in L.KERNEL['snr']:
            vals = []
            for R, f in zip(refs, folds):
                pred, _ = R.predict(G, snr, D['cells'][f])
                vals.append(A.val_scores(D['vals'][f], pred))
            res.append((dict(ref, len_t=lt, len_x=lx, snr=snr), vals))
    return res


def run(a):
    base = ROOT / 'runs' / f'sweep_{a.dataset}'
    D = A.case_data(a.dataset, a.case)
    cols, folds = detector_folds(D)
    spread = D['vals'].std(0)
    t0 = time.time()
    if a.model == 'arz':
        grid = A.GRID
        refs = A.configs({k: grid[k] for k in A.REF_KEYS})
        args = [(a.dataset, a.case, r, grid) for r in refs]
        job, select_dir, method = arz_job, base / 'select_detector_hcgp', 'hcgp'
        out = base / 'hcgp' / f'hcgp_{a.case}.json'
    else:
        args = [(a.dataset, a.case, r) for r in L.REFS]
        job, select_dir, method = lwr_job, base / 'select_detector_hcgp_lwr', 'hcgp_lwr'
        out = base / 'hcgp_lwr' / f'hcgp_lwr_{a.case}.json'
    results = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(job, *zip(*args))):
            results += _rows(res, spread)
            print(f'{time.time() - t0:7.0f}s reference {i + 1}/{len(args)} done', flush=True)
    results.sort(key=lambda r: r['criterion'])
    best = results[0]['cfg']
    select_dir.mkdir(parents=True, exist_ok=True)
    (select_dir / f'{method}_{a.case}.json').write_text(json.dumps(dict(
        dataset=a.dataset, case=a.case, method=method, spread=spread.tolist(),
        validation=dict(mode='detector', columns=cols.tolist(), cells=[int(f.sum()) for f in folds]),
        seconds=time.time() - t0, best=results[0], top=results[:10], results=results), indent=1))
    path = (A.refit_case if a.model == 'arz' else L.refit_case)(a.dataset, a.case, best, out)
    print('selected', json.dumps(best), '\nrefit', path, json.dumps(json.loads(Path(path).read_text())['scores']), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['arz', 'lwr'])
    ap.add_argument('--dataset', default='ngsim_20m10s')
    ap.add_argument('--case', default='loop4')
    ap.add_argument('--workers', type=int, default=8)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
