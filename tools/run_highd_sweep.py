import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
from refit_given import load_given
from revision_cases import sweep_cases
SEEDS = (0, 1, 2, 3, 4)
METHODS = ('gprot', 'pinn_arz', 'pinn_lwr', 'prgp_arz', 'prgp_lwr', 'tfgan', 'asm')
TFGAN_STEPS = 10000
COMP = ('diag_full_arz', 'diag_full_lwr')


def diag_model(method):
    return method.rsplit('_', 1)[1]


def case_label(case):
    rate, _, seed = case.partition('s')
    return f'rate{rate}_seed{seed or 0}'


def pegp_cfg(dataset, method, case):
    return load_given(ROOT / 'configs' / 'pegp' / dataset)[method][case]


def result_path(out, dataset, method, case):
    if method in COMP:
        return out / 'kernel_diagnostics' / 'full_model' / f'pegp_{diag_model(method)}_{case_label(case)}.json'
    return ROOT / 'runs' / 'baselines' / dataset / f'{method}_{case}.json' if method != 'asm' else out / 'asm' / f'asm_{case}.json'


def command(out, dataset, method, case):
    py = sys.executable
    if method in COMP:
        m = diag_model(method)
        return [py, str(TOOLS / 'pegp_components.py'), 'run', m, '--dataset', dataset, '--case', case,
                '--out', str(result_path(out, dataset, method, case)),
                '--cfg', json.dumps(pegp_cfg(dataset, f'pegp_{m}', case)), '--save-model']
    if method.startswith('pinn'):
        return [py, str(TOOLS / 'baseline_pinn.py'), dataset, case, method.split('_')[1]]
    if method == 'tfgan':
        return [py, str(TOOLS / 'baseline_tfgan.py'), dataset, case, '--no-gan', '--epochs', str(TFGAN_STEPS)]
    if method == 'asm':
        return [py, str(TOOLS / 'run_highd_sweep.py'), 'asm', '--out', str(out), '--dataset', dataset, '--case', case]
    return [py, str(TOOLS / 'baseline_gp.py'), dataset, case, method]


def done(path):
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    return 'scores' in d


def run_asm(out, dataset, case):
    from revision_cases import load_case, score
    from revision_asm import reconstruct
    coords, truth, obs, heldout, dt, dx = load_case(dataset, case)
    t0 = time.time()
    pred = reconstruct(coords, obs, dt, dx)
    path = result_path(out, dataset, 'asm', case)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix('.npz'), prediction=pred)
    path.write_text(json.dumps(dict(dataset=dataset, case=case, method='asm', seconds=time.time() - t0,
                                    scores=score(truth, pred, heldout)), indent=1))


def run(args):
    out = Path(args.out)
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    cases = [c for r in args.rates for c in sweep_cases(args.dataset, r, SEEDS)] + args.extra_cases
    jobs = [(m, c) for c in cases for m in args.methods]
    jobs.sort(key=lambda j: not j[0].startswith('diag'))
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
    dataset = args.dataset

    def work(job):
        method, case = job
        path = result_path(out, dataset, method, case)
        if done(path):
            return method, case, 'skip', 0.
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(out / 'logs' / f'{method}_{case}.log', 'w') as log:
            code = subprocess.call(command(out, dataset, method, case), cwd=TOOLS,
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
        status = 'ok' if code == 0 and done(path) else f'FAILED ({code})'
        print(f'{time.strftime("%H:%M:%S")} {method:9s} {case:6s} {status} {time.time() - t0:6.0f}s', flush=True)
        return method, case, status, time.time() - t0

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(work, jobs))
    failed = [r for r in results if r[2].startswith('FAILED')]
    print(f'finished: {len(results) - len(failed)} ok/skipped, {len(failed)} failed', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['run', 'asm'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--dataset', default='highd_20m10s')
    ap.add_argument('--case')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--rates', default='10,20,30,40,50')
    ap.add_argument('--extra-cases', default='')
    a = ap.parse_args()
    a.rates = [int(r) for r in a.rates.split(',') if r]
    a.extra_cases = [c for c in a.extra_cases.split(',') if c]
    a.methods = a.methods.split(',')
    a.out = str(Path(a.out).resolve())
    {'run': run, 'asm': lambda a: run_asm(Path(a.out), a.dataset, a.case)}[a.action](a)
