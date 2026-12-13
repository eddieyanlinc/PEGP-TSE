import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from jobs import has, pool


def load_given(folder):
    given = {}
    for f in sorted(Path(folder).glob('*.json')):
        d = json.loads(f.read_text())
        for method, cfg in d.items():
            if method != 'cases':
                given.setdefault(method, {}).update({case: cfg for case in d['cases']})
    return given


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--given', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    jobs = []
    for method, per_case in load_given(a.given).items():
        for case, cfg in per_case.items():
            path = out / f'{method}_{case}.json'
            cmd = [sys.executable, str(TOOLS / 'pegp_fit.py'), method.split('_')[1], '--dataset', a.dataset,
                   '--case', case, '--cfg', json.dumps(cfg), '--out', str(path)]
            jobs.append((f'{method} {case}', cmd, out / 'logs' / f'{method}_{case}.log', lambda p=path: has(p, 'scores')))
    sys.exit(1 if pool(jobs, a.workers, a.threads) else 0)


if __name__ == '__main__':
    main()
