import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from jobs import pool
from revision_cases import sweep_cases

OUT = TOOLS.parent / 'runs' / 'baselines'
TAG = '_conv'
COST = dict(gprot=0, pinn_lwr=1, pinn_arz=1, prgp_lwr=2, prgp_arz=2)


def converged_result(path):
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    return d.get('training') is not None or (d.get('info') or {}).get('converge_rule') is not None


def command(dataset, method, case):
    py = sys.executable
    extra = ['--converge', '--tag', TAG]
    if method.startswith('pinn'):
        return [py, str(TOOLS / 'baseline_pinn.py'), dataset, case, method.split('_')[1], *extra]
    return [py, str(TOOLS / 'baseline_gp.py'), dataset, case, method, *extra]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--rates', default='10,20,30,40,50')
    ap.add_argument('--extra-cases', default='')
    ap.add_argument('--methods', default=','.join(COST))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    cases = [c for r in a.rates.split(',') for c in sweep_cases(a.dataset, int(r))]
    cases += [c for c in a.extra_cases.split(',') if c]
    logs = OUT / a.dataset / 'logs_conv'
    logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for method in sorted(a.methods.split(','), key=COST.get):
        for case in cases:
            path = OUT / a.dataset / f'{method}{TAG}_{case}.json'
            jobs.append((f'{method}{TAG} {case}', command(a.dataset, method, case),
                         logs / f'{method}{TAG}_{case}.log', lambda p=path: converged_result(p)))
    sys.exit(1 if pool(jobs, a.workers, a.threads) else 0)


if __name__ == '__main__':
    main()
