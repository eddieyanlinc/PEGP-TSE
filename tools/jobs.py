import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def running_elsewhere(cmd):
    want = [str(c).encode() for c in cmd]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc / 'cmdline').read_bytes().split(b'\0')[:-1]
        except OSError:
            continue
        if args == want and int(proc.name) != os.getpid():
            return True
    return False


def gpu_memory_used_mib():
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'])
        return int(out.split()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return 0


FIT_SCRIPTS = (b'/tools/pegp_fit.py', b'/tools/baseline_gp.py', b'/tools/baseline_pinn.py', b'/tools/baseline_tfgan.py',
               b'/tools/pegp_components.py')


def mps_clients():
    n = 0
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if (any(s in (proc / 'cmdline').read_bytes() for s in FIT_SCRIPTS)
                    and b'CUDA_MPS_PIPE_DIRECTORY=' in (proc / 'environ').read_bytes()):
                n += 1
        except OSError:
            continue
    return n


_launch = threading.Lock()


def pool(jobs, workers, threads):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONUNBUFFERED='1')
    limit = int(os.environ.get('PEGP_MAX_GPU_MIB', 0))
    max_clients = int(os.environ.get('PEGP_MAX_MPS_CLIENTS', 46)) if 'CUDA_MPS_PIPE_DIRECTORY' in os.environ else None

    def work(job, wait=False):
        name, cmd, log, check = job
        if check():
            return 'skip'
        if running_elsewhere(cmd):
            if not wait:
                return 'busy'
            while running_elsewhere(cmd):
                time.sleep(60)
            if check():
                return 'skip'
        t0 = time.time()
        with open(log, 'w') as f:
            if limit:
                with _launch:
                    while gpu_memory_used_mib() > limit or (max_clients and mps_clients() >= max_clients):
                        time.sleep(30)
                    proc = subprocess.Popen(cmd, cwd=TOOLS, stdout=f, stderr=subprocess.STDOUT, env=env)
                    time.sleep(15)
            else:
                proc = subprocess.Popen(cmd, cwd=TOOLS, stdout=f, stderr=subprocess.STDOUT, env=env)
            code = proc.wait()
        status = 'ok' if code == 0 and check() else f'FAILED ({code})'
        print(f'{time.strftime("%H:%M:%S")} {name:24s} {status} {time.time() - t0:6.0f}s', flush=True)
        return status

    with ThreadPoolExecutor(workers) as ex:
        status = list(ex.map(work, jobs))
        deferred = [job for job, s in zip(jobs, status) if s == 'busy']
        if deferred:
            print(f'{len(deferred)} jobs are running in another process; waiting for them', flush=True)
            status = [s for s in status if s != 'busy'] + list(ex.map(lambda job: work(job, wait=True), deferred))
    failed = sum(s.startswith('FAILED') for s in status)
    print(f'finished: {len(status) - failed} ok/skipped, {failed} failed', flush=True)
    return failed


def has(path, key):
    return path.exists() and key in json.loads(path.read_text())
