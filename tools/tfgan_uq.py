import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

RUNS = ROOT / 'runs' / 'baselines'
REF = RUNS / 'highd_20m10s'
UQ = ROOT / 'results' / 'uq_highd'
RATES = (10, 20, 30, 40, 50)
SEEDS = range(5)
EPOCHS = 10000
METHOD = 'tfgan_uq'


def case_name(rate, seed):
    return f'{rate}' if seed == 0 else f'{rate}s{seed}'


def fit(a):
    import torch
    import baseline_tfgan as bt
    from revision_cases import score

    draws = []
    original_test = bt.RealNVP_lz.test

    def recording_test(self, c):
        out = original_test(self, c)
        if not torch.is_grad_enabled():
            draws.append(torch.cat(out, 1).detach().clone())
        return out

    bt.RealNVP_lz.test = recording_test


    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    coords, truth, obs, heldout, dt, dx = bt.load_case(a.dataset, a.case)
    t0 = time.time()
    cfg = dict(bt.CFG, epochs=EPOCHS)
    pred, info = bt.tfgan(coords, obs, dt, dx, device, gan=False, cfg=cfg)
    seconds = time.time() - t0


    bt.RealNVP_lz.test = original_test
    if len(draws) != cfg['samples']:
        raise RuntimeError(f'recorded {len(draws)} draws, expected {cfg["samples"]}')
    stack = torch.stack(draws)
    check = stack.mean(0).cpu().numpy().reshape(*obs.shape[:2], 2)
    check[..., 0] *= 1000
    if not np.array_equal(check, pred):
        raise RuntimeError('mean of the recorded draws differs from the baseline prediction')
    samples = stack.cpu().numpy().reshape(len(draws), *obs.shape[:2], 2)
    samples[..., 0] *= 1000
    sd = samples.astype(np.float64).std(0, ddof=1)

    result = dict(dataset=a.dataset, case=a.case, method=METHOD, seconds=seconds,
                  scores=score(truth, pred, heldout), dt=dt, dx=dx, info=info,
                  note='baseline_tfgan.tfgan, main-table configuration; draws recorded for the uncertainty')
    out = RUNS / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'{METHOD}_{a.case}.npz', prediction=pred, sd=sd, draws=samples)
    (out / f'{METHOD}_{a.case}.json').write_text(json.dumps(result, indent=1))
    print('RESULT', json.dumps(result['scores']), flush=True)


def sample_metrics(draws, truth, test):
    from uq_metrics import FIELDS, LEVELS
    out = {}
    for k, f in enumerate(FIELDS):
        use = test & np.isfinite(truth[..., k])
        x = draws[:, use, k].astype(np.float64)
        y = truth[..., k][use]
        res = {}
        for q in LEVELS:
            lo, hi = np.quantile(x, [.5 - q / 2, .5 + q / 2], axis=0)
            res[f'sample_picp_{q}'] = float(((y >= lo) & (y <= hi)).mean())
            res[f'sample_mpiw_{q}'] = float((hi - lo).mean())
        xs = np.sort(x, 0)
        s = len(xs)
        w = (2 * np.arange(1, s + 1) - s - 1)[:, None]
        pair = (w * xs).sum(0) * 2 / s ** 2
        res['sample_crps'] = float(np.mean(np.abs(x - y).mean(0) - pair / 2))
        out[f] = res
    return out


def score_all(a):
    from revision_cases import load_case, score
    from uq_metrics import metrics
    src = Path(a.src)
    out = Path(a.out)
    (out / 'metrics').mkdir(parents=True, exist_ok=True)
    (out / 'fields').mkdir(exist_ok=True)
    for rate in RATES:
        for seed in SEEDS:
            case = case_name(rate, seed)
            path = src / f'{METHOD}_{case}.npz'
            if not path.exists():
                print('missing', path)
                continue
            coords, truth, obs, heldout, dt, dx = load_case('highd_20m10s', case)
            with np.load(path) as z:
                mean, sd, draws = z['prediction'], z['sd'], z['draws']
            run = json.loads(path.with_suffix('.json').read_text())
            ref = json.loads((REF / f'tfgan_{case}.json').read_text())
            cfg_run, cfg_ref = run['info']['cfg'], ref['info']['cfg']
            if cfg_run != cfg_ref or run['info']['gan'] != ref['info']['gan']:
                raise ValueError(f'{case}: configuration differs from the main-table run: {cfg_run} vs {cfg_ref}')
            s = score(truth, mean, heldout)
            res = dict(method='tfgan', dataset='highd_20m10s', rate=rate, seed=seed,
                       source=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                       scores=s,
                       observation=metrics(mean, sd, truth, heldout),
                       sample=sample_metrics(draws, truth, heldout))
            (out / 'metrics' / f'tfgan_rate{rate}_seed{seed}.json').write_text(json.dumps(res, indent=1))
            np.savez_compressed(out / 'fields' / f'tfgan_rate{rate}_seed{seed}.npz', mean=mean, sd=sd,
                                heldout=heldout)
            o, p = res['observation'], res['sample']
            print(f'tfgan {rate:2d}% s{seed}  PICP95 rho {o["density"]["picp_0.95"]:.3f} '
                  f'u {o["speed"]["picp_0.95"]:.3f} (sample {p["density"]["sample_picp_0.95"]:.3f} / '
                  f'{p["speed"]["sample_picp_0.95"]:.3f})', flush=True)
    table(out)


def table(out):
    rows = {}
    for d in (UQ / 'metrics', out / 'metrics'):
        for p in sorted(d.glob('*_rate*_seed*.json')):
            r = json.loads(p.read_text())
            if r['rate'] in RATES and r['method'] in ('pegp_lwr', 'pegp_arz', 'tfgan'):
                rows.setdefault((r['method'], r['rate']), []).append(r)
    names = dict(pegp_lwr='PEGP-LWR', pegp_arz='PEGP-ARZ', tfgan='TrafficFlowGAN')
    cols = [('PICP 0.95', 'picp_0.95', 3), ('PICP 0.90', 'picp_0.9', 3), ('MPIW 0.95', 'mpiw_0.95', 2),
            ('NLL', 'nll', 3), ('CRPS', 'crps', 3)]

    def cell(v, d):
        v = np.asarray(v, float)
        return f'{v.mean():.{d}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{d}f}'

    lines = ['# Predictive uncertainty, HighD test cells: TrafficFlowGAN vs PEGP (mean ± sd over probe seeds)', '',
             'Gaussian N(mu, sigma^2) per cell for all methods (PEGP: observation-space sigma; TrafficFlowGAN: mean and '
             'sd of 100 generator draws). MPIW in veh/km (density) and m/s (speed).', '']
    for f, unit in (('speed', 'm/s'), ('density', 'veh/km')):
        lines += [f'## {f} ({unit})', '', '| method | rate | n seeds | ' + ' | '.join(c for c, _, _ in cols) + ' |',
                  '|---|---|---|' + '---|' * len(cols)]
        for m in names:
            for rate in RATES:
                rs = rows.get((m, rate))
                if rs:
                    lines.append(f'| {names[m]} | {rate}% | {len(rs)} | ' +
                                 ' | '.join(cell([x['observation'][f][k] for x in rs], d) for _, k, d in cols) + ' |')
        lines.append('')
    lines += ['## TrafficFlowGAN, empirical intervals of the 100 draws (no Gaussian assumption)', '',
              '| output | rate | sample PICP 0.95 | sample PICP 0.90 | sample MPIW 0.95 | sample CRPS |',
              '|---|---|---|---|---|---|']
    for f in ('speed', 'density'):
        for rate in RATES:
            rs = rows.get(('tfgan', rate))
            if rs:
                lines.append(f'| {f} | {rate}% | ' + ' | '.join(
                    cell([x['sample'][f][k] for x in rs], d) for k, d in
                    (('sample_picp_0.95', 3), ('sample_picp_0.9', 3), ('sample_mpiw_0.95', 2), ('sample_crps', 3))) + ' |')
    lines += ['', '## mean |error| by sigma quintile (lowest -> highest sigma), seed mean', '']
    for f in ('speed',):
        lines += [f'### {f}', '', '| method | rate | Q1 | Q2 | Q3 | Q4 | Q5 |', '|---|---|---|---|---|---|---|']
        for m in names:
            for rate in RATES:
                rs = rows.get((m, rate))
                if rs:
                    q = np.mean([x['observation'][f]['abs_error_by_sd_quintile'] for x in rs], 0)
                    lines.append(f'| {names[m]} | {rate}% | ' + ' | '.join(f'{v:.3f}' for v in q) + ' |')
        lines.append('')
    (out / 'table_uq_tfgan.md').write_text('\n'.join(lines) + '\n')
    print(out / 'table_uq_tfgan.md')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='action', required=True)
    f = sub.add_parser('fit')
    f.add_argument('dataset')
    f.add_argument('case')
    s = sub.add_parser('score')
    s.add_argument('--src', default=str(RUNS / 'highd_20m10s'))
    s.add_argument('--out', default=str(UQ / 'tfgan'))
    a = ap.parse_args()
    fit(a) if a.action == 'fit' else score_all(a)


if __name__ == '__main__':
    main()
