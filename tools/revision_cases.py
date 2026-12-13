import json
import re
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
FIELDS = ('density','speed')

MITRA_EDIE = {f'mitra_{c.lower()}': f'mitra_edie/{c}/lane4/20m10s' for c in ('T3', 'T4', 'T8')}
HIGHD_EDIE = {'highd_20m10s': 'highd_edie_20m10s',
              'ngsim_20m10s': 'ngsim_us101_edie_20m10s', **MITRA_EDIE}
HIGHD_ALL = tuple(HIGHD_EDIE)


def station_grid(coords):
    x = coords[0, :, 1]
    return not np.allclose(x, np.arange(len(x)))


def sweep_cases(dataset, rate, seeds=(0, 1, 2, 3, 4)):
    names = [f'{rate}' if s == 0 else f'{rate}s{s}' for s in seeds]
    if dataset != 'pems':
        return names
    seen, keep = set(), []
    for name, s in zip(names, seeds):
        folder = f'missing_{rate:02}_stations' + (f'_s{s}' if s else '')
        held = frozenset(np.load(DATA / 'pems' / 'observations' / folder / 'heldout_station_ids.npy').tolist())
        if held not in seen:
            seen.add(held)
            keep.append(name)
    return keep


def unit_factors(dataset, speed_factor, density_factor):
    if dataset in (*HIGHD_ALL, 'pems'):
        if dataset == 'pems' and (speed_factor is not None or density_factor is not None):
            raise ValueError('pems is stored in m/s and veh/km/lane')
        return (1 if speed_factor is None else speed_factor, 1 if density_factor is None else density_factor)
    raise ValueError(dataset)


def highd_tag(case):
    match = re.fullmatch(r'(\d+)(?:s(\d+))?', str(case))
    if not match:
        raise ValueError(f'Probe case must look like 10 or 10s3, got {case!r}')
    rate, seed = int(match[1]), int(match[2] or 0)
    return f'{rate:02}pct' + (f'_s{seed}' if seed else '')


LOOP4_Y = (60., 180., 300., 420.)


def loop_columns(dx, n_space, positions=LOOP4_Y):
    cols = [int(y // dx) for y in positions]
    if max(cols) >= n_space:
        raise ValueError(f'detector beyond the section ({n_space * dx:.0f} m)')
    return cols


def load_highd(dataset, case, *, dt=None, dx=None):
    base = DATA / HIGHD_EDIE[dataset]
    meta = json.loads((base / 'meta.json').read_text())
    truth = np.stack([np.load(base / f'full_{f}.npy') for f in FIELDS], -1)
    if case == 'loop4':
        obs = np.full_like(truth, np.nan)
        cols = loop_columns(meta['dx_m'], truth.shape[1])
        obs[:, cols] = truth[:, cols]
        return truth, obs, (meta['dt_s'] if dt is None else dt), (meta['dx_m'] if dx is None else dx)
    tag = highd_tag(case)
    obs = np.stack([np.load(base / 'observations' / f'observed_{f}_{tag}.npy') for f in FIELDS], -1)
    return truth, obs, (meta['dt_s'] if dt is None else dt), (meta['dx_m'] if dx is None else dx)


def highd_probe_cells(dataset, case):
    import pandas as pd
    base = DATA / HIGHD_EDIE[dataset]
    meta = json.loads((base / 'meta.json').read_text())
    probes = np.load(base / 'observations' / f'probe_ids_{highd_tag(case)}.npy')
    cells = {}
    if (base / 'segments.csv.gz').exists():
        samples = pd.read_csv(base / 'segments.csv.gz', usecols=['veh', 'i', 'j'])
        samples = samples[samples['veh'].isin(probes)]
        for pid, g in samples.groupby('veh'):
            grid = np.zeros(meta['shape'], dtype=bool)
            grid[g['i'].to_numpy(), g['j'].to_numpy()] = True
            cells[pid] = grid
        return probes, cells
    samples = pd.read_csv(base / 'lane_samples.csv.gz', usecols=['id', 't', 's'])
    samples = samples[samples['id'].isin(probes)]
    for pid, g in samples.groupby('id'):
        grid = np.zeros(meta['shape'], dtype=bool)
        grid[(g['t'] // meta['dt_s']).astype(int), (g['s'] // meta['dx_m']).astype(int)] = True
        cells[pid] = grid
    return probes, cells


def load_case(dataset, case, *, dt=None, dx=None, speed_factor=None, density_factor=None):
    speed_factor, density_factor = unit_factors(dataset, speed_factor, density_factor)
    base = DATA / dataset
    def load_pair(pattern):
        return np.stack([np.load(base / pattern.format(field=field)) for field in FIELDS], -1)
    if dataset == 'pems':
        if dt is not None or dx is not None:
            raise ValueError('PeMS coordinates come from the station positions and timestamps')
        match = re.fullmatch(r'(\d+)(?:s(\d+))?', str(case))
        if not match:
            raise ValueError(f'PeMS case must look like 4 or 4s2, got {case!r}')
        folder = base / 'observations' / (f'missing_{int(match[1]):02}_stations' + (f'_s{match[2]}' if match[2] and int(match[2]) else ''))
        truth = load_pair('full_{field}.npy')
        obs = np.stack([np.load(folder / f'observed_{field}.npy') for field in FIELDS], -1)
        test = np.load(folder / 'test_mask.npy')
        times, positions = np.load(base / 'time_s.npy'), np.load(base / 'space_m.npy')
        dt = float(np.median(np.diff(times)))
        dx = float((positions[-1] - positions[0]) / (len(positions) - 1))
        t, x = np.meshgrid((times - times[0]) / dt, (positions - positions[0]) / dx, indexing='ij')
    elif dataset in HIGHD_ALL:
        truth, obs, dt, dx = load_highd(dataset, case, dt=dt, dx=dx)
        factor = np.array([density_factor,speed_factor])
        truth,obs = truth*factor,obs*factor
        t,x = np.indices(truth.shape[:2])
        test = np.ones(t.shape,dtype=bool)
    else:
        raise ValueError(dataset)
    if not all(np.isfinite(value) and value > 0 for value in (dt, dx, speed_factor, density_factor)) or truth.shape != obs.shape:
        raise ValueError('Invalid grid alignment or spacing')
    seen = np.isfinite(obs)
    if not np.array_equal(seen[...,0],seen[...,1]):
        raise ValueError('Different speed/density observation masks require an explicit paired-observation protocol')
    return np.stack((t,x),-1),truth,obs,test & ~seen[...,0],dt,dx


def score(truth,pred,heldout):
    if pred.shape != truth.shape or heldout.shape != truth.shape[:-1]:
        raise ValueError('Reference, predictions and evaluation mask have incompatible shapes')
    result = {}
    for i,name in enumerate(FIELDS):
        use = heldout & np.isfinite(truth[...,i])
        errors = pred[...,i][use]-truth[...,i][use]
        if not len(errors) or not np.isfinite(errors).all():
            raise ValueError(f'{name}: empty evaluation set or nonfinite predictions on required cells')
        result[name] = dict(n=int(len(errors)),mae=float(np.abs(errors).mean()),rmse=float(np.mean(errors**2)**.5))
    return result
