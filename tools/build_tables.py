import argparse
import json
from pathlib import Path

import numpy as np

from revision_cases import sweep_cases

ROOT = Path(__file__).resolve().parents[1]
METRICS = (('speed', 'mae'), ('speed', 'rmse'), ('density', 'mae'), ('density', 'rmse'))


def sources(ds):
    sweep, base = ROOT / 'runs' / f'sweep_{ds}', ROOT / 'runs' / 'baselines' / ds
    gprot = 'gprot' if ds in ('highd_20m10s', 'ngsim_20m10s') else 'gprot_conv'
    return [('pegp_lwr', sweep / 'pegp_final' / 'pegp_lwr_{c}.json'), ('pegp_arz', sweep / 'pegp_final' / 'pegp_arz_{c}.json'),
            ('hcgp', sweep / 'hcgp' / 'hcgp_{c}.json'), ('hcgp_lwr', sweep / 'hcgp_lwr' / 'hcgp_lwr_{c}.json'),
            ('gprot', base / f'{gprot}_{{c}}.json'),
            *[(m, base / f'{m}_conv_{{c}}.json') for m in ('pinn_lwr', 'pinn_arz', 'prgp_lwr', 'prgp_arz')],
            ('tfgan', base / 'tfgan_{c}.json'), ('asm', sweep / 'asm' / 'asm_{c}.json')]


def scores(path):
    d = json.loads(path.read_text())
    s = d['scores']
    return [s[f][m] for f, m in METRICS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--rates', default='10,20,30,40,50')
    ap.add_argument('--extra-cases', default='')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'tables'))
    a = ap.parse_args()
    groups = [(int(r), sweep_cases(a.dataset, int(r))) for r in a.rates.split(',')]
    groups += [(c, [c]) for c in a.extra_cases.split(',') if c]
    rows, lines = [], []
    head = '| masked stations |' if a.dataset == 'pems' else '| rate |'
    lines += [head + ' method | n | speed MAE | speed RMSE | density MAE | density RMSE |', '|---|---|---|---|---|---|---|']
    for rate, cases in groups:
        block = []
        for method, pattern in sources(a.dataset):
            found = [Path(str(pattern).format(c=c)) for c in cases]
            found = [p for p in found if p.exists()]
            if not found:
                continue
            if len(found) != len(cases):
                print(f'# {method} {rate}: {len(found)} of {len(cases)} cases, skipped')
                continue
            v = np.array([scores(p) for p in found])
            sd = v.std(0, ddof=1) if len(v) > 1 else np.zeros(4)
            block.append(dict(rate=rate, method=method, seeds=len(v), mean=v.mean(0).tolist(), std=sd.tolist(), runs=v.tolist()))
        if not block:
            continue
        best = np.min([r['mean'] for r in block], axis=0)
        for r in block:
            cells = [f"{m:.3f}{'*' if m == b else ''} ± {s:.3f}" for m, s, b in zip(r['mean'], r['std'], best)]
            lines.append(f"| {rate} | {r['method']} | {r['seeds']} | " + ' | '.join(cells) + ' |')
        rows += block
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{a.dataset}.md').write_text('\n'.join(lines) + '\n')
    (out / f'{a.dataset}.json').write_text(json.dumps(dict(columns=['speed_mae', 'speed_rmse', 'density_mae', 'density_rmse'],
                                                            rows=rows), indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
