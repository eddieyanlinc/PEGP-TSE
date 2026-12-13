import argparse
import json
import time

import numpy as np
import pandas as pd

from mitra_edie import ROOT, SEL_PATH, crossing, load, pieces

RATES = (20, 30, 40, 50)


def vehicle_cells(seg, t_edges, x_edges):
    nt, nx = len(t_edges) - 1, len(x_edges) - 1
    dtc, dxc = t_edges[1] - t_edges[0], x_edges[1] - x_edges[0]
    a, b = seg['a'], seg['b']
    lt = crossing(seg['t0'], seg['t1'], a, b, t_edges[0], dtc, nt)
    lx = crossing(seg['x0'], seg['x1'], a, b, x_edges[0], dxc, nx)
    bp = np.sort(np.stack([a, np.where(np.isnan(lt), b, lt), np.where(np.isnan(lx), b, lx), b], 1), 1)
    out = []
    for k in range(3):
        lo, hi = bp[:, k], bp[:, k + 1]
        ok = hi > lo
        lo, hi = lo[ok], hi[ok]
        t0, t1, x0, x1 = (seg[n][ok] for n in ('t0', 't1', 'x0', 'x1'))
        m = .5 * (lo + hi)
        it = np.floor((t0 + m * (t1 - t0) - t_edges[0]) / dtc).astype(int)
        ix = np.floor((x0 + m * (x1 - x0) - x_edges[0]) / dxc).astype(int)
        inside = (it >= 0) & (it < nt) & (ix >= 0) & (ix < nx)
        dT = ((hi - lo) * (t1 - t0))[inside]
        out.append(np.stack([seg['vid'][ok][inside], (it * nx + ix)[inside]], 1)[dT > 0])
    return np.unique(np.concatenate(out), axis=0)


def save_or_check(path, arr):
    if path.exists():
        if not np.array_equal(np.load(path), arr, equal_nan=arr.dtype.kind == 'f'):
            raise RuntimeError(f'{path} differs from the recomputed array')
        return 'same'
    np.save(path, arr)
    return 'new'


def build(campaign, lane, grid, sel, rates=RATES):
    d = ROOT / 'data' / 'mitra_edie' / campaign / f'lane{lane}' / grid
    meta = json.loads((d / 'meta.json').read_text())
    nt, nx = meta['shape']
    t_edges, x_edges = np.load(d / 'time_edges_s.npy'), np.load(d / 'space_edges_m.npy')
    speed, density = np.load(d / 'full_speed.npy'), np.load(d / 'full_density.npy')
    valid, count = np.load(d / 'valid_mask.npy'), np.load(d / 'vehicle_count.npy')
    seg, _ = pieces(load(campaign, sel), lane)
    pairs = vehicle_cells(seg, t_edges, x_edges)
    i, j = pairs[:, 1] // nx, pairs[:, 1] % nx
    per_cell = np.bincount(pairs[:, 1], minlength=nt * nx).reshape(nt, nx)
    if not np.array_equal(per_cell, count):
        raise RuntimeError(f'{campaign}: vehicles per cell differ from vehicle_count.npy')
    if not valid[i, j].all():
        raise RuntimeError(f'{campaign}: a visited cell is not valid')
    seg_df = pd.DataFrame(dict(veh=pairs[:, 0], i=i, j=j))
    if (d / 'segments.csv.gz').exists():
        old = pd.read_csv(d / 'segments.csv.gz')
        if not (old.shape == seg_df.shape and (old.to_numpy() == seg_df.to_numpy()).all()):
            raise RuntimeError(f'{campaign}: segments.csv.gz differs from the recomputed one')
    else:
        seg_df.to_csv(d / 'segments.csv.gz', index=False)
    ids = np.unique(pairs[:, 0])
    obs_dir = d / 'observations'
    obs_dir.mkdir(exist_ok=True)
    summary, written = {}, dict(new=0, same=0, mixed=0)
    old_summary = json.loads((obs_dir / 'summary.json').read_text()) if (obs_dir / 'summary.json').exists() else {}
    for seed in range(5):
        order = np.random.default_rng(seed).permutation(ids)
        for rate in rates:
            probes = order[:max(1, int(round(len(order) * rate / 100)))]
            mine = np.isin(pairs[:, 0], probes)
            visited = np.zeros((nt, nx), dtype=bool)
            visited[i[mine], j[mine]] = True
            tag = f'{rate:02d}pct' + (f'_s{seed}' if seed else '')
            status = {save_or_check(obs_dir / f'observed_speed_{tag}.npy', np.where(visited, speed, np.nan)),
                      save_or_check(obs_dir / f'observed_density_{tag}.npy', np.where(visited, density, np.nan)),
                      save_or_check(obs_dir / f'probe_ids_{tag}.npy', probes)}
            written[status.pop() if len(status) == 1 else 'mixed'] += 1
            summary[tag] = dict(probe_vehicles=int(len(probes)))
    (obs_dir / 'summary.json').write_text(json.dumps(dict(
        campaign=campaign, lane=lane, grid=grid, vehicles=int(len(ids)),
        rates=sorted(set(old_summary.get('rates', [])) | set(rates)), seeds=list(range(5)),
        sampling='np.random.default_rng(seed).permutation(sorted vehicle ids); first max(1, round(n p / 100)); nested',
        observation='Edie cell values (all vehicles) on the cells visited by the probes',
        tool='tools/mitra_probes.py', created=old_summary.get('created', time.strftime('%Y-%m-%dT%H:%M:%S')),
        updated=time.strftime('%Y-%m-%dT%H:%M:%S'), cases={**old_summary.get('cases', {}), **summary}), indent=1))
    if written['mixed']:
        raise RuntimeError(f'{campaign}: some cases were partly present')
    print(campaign, f'{len(ids)} vehicles; cases new {written["new"]}, identical {written["same"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaigns', default='T3,T4,T8')
    ap.add_argument('--lane', type=int, default=4)
    ap.add_argument('--grid', default='20m10s')
    ap.add_argument('--rates', default=','.join(map(str, RATES)))
    a = ap.parse_args()
    sel = json.loads(SEL_PATH.read_text())
    for c in a.campaigns.split(','):
        build(c, a.lane, a.grid, sel, tuple(int(r) for r in a.rates.split(',')))


if __name__ == '__main__':
    main()
