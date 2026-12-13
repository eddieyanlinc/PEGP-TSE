import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEL_PATH = ROOT / 'configs' / 'mitra_nullspace' / 'selection.json'
DIRECTION_SIGN = -1.0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(campaign, sel):
    f = ROOT / sel['data']['hashes'][campaign]['stitched_csv']
    d = pd.read_csv(f, usecols=['Vehicle_ID', 'Time [s]', 'x [m]', 'y [m]', 'Speed [km/h]', 'Lane'])
    d.columns = ['id', 't', 'x', 'y', 'v_kmh', 'lane']
    d = d.sort_values(['id', 't'], kind='stable').reset_index(drop=True)
    fr = sel['road_frame']
    s = (d[['x', 'y']].to_numpy() - np.array(fr['origin_utm'])) @ np.array(fr['axis'])
    return dict(id=d['id'].to_numpy(np.int64), t=d['t'].to_numpy(float), x=DIRECTION_SIGN * s,
                v=d['v_kmh'].to_numpy(float) / 3.6, lane=d['lane'].to_numpy(np.int64))


def pieces(tr, lane):
    same = tr['id'][1:] == tr['id'][:-1]
    l0, l1 = tr['lane'][:-1], tr['lane'][1:]
    both, out_, in_ = same & (l0 == lane) & (l1 == lane), same & (l0 == lane) & (l1 != lane), same & (l0 != lane) & (l1 == lane)
    keep = both | out_ | in_
    a = np.where(in_, .5, 0.)[keep]
    b = np.where(out_, .5, 1.)[keep]
    sl = lambda k: tr[k][:-1][keep]
    sr = lambda k: tr[k][1:][keep]
    seg = dict(t0=sl('t'), t1=sr('t'), x0=sl('x'), x1=sr('x'), v0=sl('v'), v1=sr('v'), a=a, b=b, vid=sl('id'))
    mid = lambda m: (.5 * (tr['t'][:-1][m] + tr['t'][1:][m]), .5 * (tr['x'][:-1][m] + tr['x'][1:][m]))
    return seg, dict(into=mid(in_), out=mid(out_))


def crossing(p0, p1, la, lb, origin, width, n):
    pa, pb = p0 + la * (p1 - p0), p0 + lb * (p1 - p0)
    ia, ib = np.floor((pa - origin) / width), np.floor((pb - origin) / width)
    if np.any(np.abs(ia - ib) > 1):
        raise ValueError('a trajectory segment crosses more than one cell edge of the same axis')
    edge = origin + np.maximum(ia, ib) * width
    with np.errstate(divide='ignore', invalid='ignore'):
        lam = (edge - p0) / (p1 - p0)
    return np.where(ia != ib, lam, np.nan)


def integrate(seg, t_edges, x_edges):
    nt, nx = len(t_edges) - 1, len(x_edges) - 1
    dtc, dxc = t_edges[1] - t_edges[0], x_edges[1] - x_edges[0]
    a, b = seg['a'], seg['b']
    lt = crossing(seg['t0'], seg['t1'], a, b, t_edges[0], dtc, nt)
    lx = crossing(seg['x0'], seg['x1'], a, b, x_edges[0], dxc, nx)
    bp = np.sort(np.stack([a, np.where(np.isnan(lt), b, lt), np.where(np.isnan(lx), b, lx), b], 1), 1)
    T, D, V = (np.zeros(nt * nx) for _ in range(3))
    cells = []
    for k in range(3):
        lo, hi = bp[:, k], bp[:, k + 1]
        ok = hi > lo
        lo, hi = lo[ok], hi[ok]
        t0, t1, x0, x1 = (seg[n][ok] for n in ('t0', 't1', 'x0', 'x1'))
        m = .5 * (lo + hi)
        it = np.floor((t0 + m * (t1 - t0) - t_edges[0]) / dtc).astype(int)
        ix = np.floor((x0 + m * (x1 - x0) - x_edges[0]) / dxc).astype(int)
        inside = (it >= 0) & (it < nt) & (ix >= 0) & (ix < nx)
        w = (hi - lo)[inside]
        flat = (it * nx + ix)[inside]
        dT, dD = w * (t1 - t0)[inside], w * (x1 - x0)[inside]
        vm = (seg['v0'][ok] + m * (seg['v1'][ok] - seg['v0'][ok]))[inside]
        T += np.bincount(flat, dT, nt * nx)
        D += np.bincount(flat, dD, nt * nx)
        V += np.bincount(flat, dT * vm, nt * nx)
        cells.append(np.stack([seg['vid'][ok][inside], flat], 1)[dT > 0])
    pairs = np.unique(np.concatenate(cells), axis=0)
    count = np.bincount(pairs[:, 1], minlength=nt * nx)
    return (arr.reshape(nt, nx) for arr in (T, D, V, count))


def domain_totals(seg, t_edges, x_edges):
    T0, T1, X0, X1 = t_edges[0], t_edges[-1], x_edges[0], x_edges[-1]
    dt, dx = seg['t1'] - seg['t0'], seg['x1'] - seg['x0']
    lo_t, hi_t = (T0 - seg['t0']) / dt, (T1 - seg['t0']) / dt
    with np.errstate(divide='ignore', invalid='ignore'):
        la, lb = (X0 - seg['x0']) / dx, (X1 - seg['x0']) / dx
    lo_x = np.where(dx == 0, np.where((seg['x0'] >= X0) & (seg['x0'] < X1), -np.inf, np.inf), np.minimum(la, lb))
    hi_x = np.where(dx == 0, np.where((seg['x0'] >= X0) & (seg['x0'] < X1), np.inf, -np.inf), np.maximum(la, lb))
    lo = np.maximum.reduce([seg['a'], lo_t, lo_x])
    hi = np.minimum.reduce([seg['b'], hi_t, hi_x])
    w = np.clip(hi - lo, 0, None)
    return float((w * dt).sum()), float((w * dx).sum())


def switch_counts(points, t_edges, x_edges):
    nt, nx = len(t_edges) - 1, len(x_edges) - 1
    t, x = points
    it = np.floor((t - t_edges[0]) / (t_edges[1] - t_edges[0])).astype(int)
    ix = np.floor((x - x_edges[0]) / (x_edges[1] - x_edges[0])).astype(int)
    ok = (it >= 0) & (it < nt) & (ix >= 0) & (ix < nx)
    return np.bincount(it[ok] * nx + ix[ok], minlength=nt * nx).reshape(nt, nx)


def qa_figure(out, f, title):
    ext = [f['time_edges_s'][0], f['time_edges_s'][-1], f['space_edges_m'][0], f['space_edges_m'][-1]]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    panels = [('full_speed', 'Speed (m/s)', 'viridis'), ('full_density', 'Density (veh/km)', 'magma_r'),
              ('full_flow', 'Flow (veh/h)', 'cividis'), ('vehicle_count', 'Distinct vehicles', 'Greys'),
              ('lane_change_intensity', 'Lane-change intensity (veh/(m s))', 'Oranges')]
    for a_, (k, lab, cm) in zip(ax.flat, panels):
        cmap = plt.get_cmap(cm).copy(); cmap.set_bad('#d9d9d9')
        im = a_.imshow(np.ma.masked_invalid(f[k]).T, origin='lower', aspect='auto', extent=ext, cmap=cmap, interpolation='nearest')
        fig.colorbar(im, ax=a_, label=lab); a_.set_xlabel('Time (s)'); a_.set_ylabel('x_long (m)')
    v = f['valid_mask']
    ax[1, 2].scatter(f['full_density'][v], f['full_flow'][v], s=3, alpha=.4)
    ax[1, 2].set_xlabel('Density (veh/km)'); ax[1, 2].set_ylabel('Flow (veh/h)'); ax[1, 2].set_title('Valid cells')
    fig.suptitle(title + ' (grey: no vehicle / invalid)')
    (out / 'figs').mkdir(exist_ok=True)
    fig.savefig(out / 'figs' / 'qa.png', dpi=110)
    plt.close(fig)


def build(tr, campaign, lane, grid, sel, out, variant='signed'):
    dx, dt = sel['grids']['all'][grid]
    (X0, X1), (T0, T1) = sel['domain']['x_long_m'], sel['domain']['t_s']
    x_edges, t_edges = np.arange(X0, X1 + dx / 2, dx), np.arange(T0, T1 + dt / 2, dt)
    seg, sw = pieces(tr, lane)
    T, D, Vw, count = integrate(seg, t_edges, x_edges)
    A = dx * dt
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(T > 0, D / T, np.nan)
        raw_v = np.where(T > 0, Vw / T, np.nan)
    k, q = 1000 * T / A, 3600 * D / A
    n_in, n_out = switch_counts(sw['into'], t_edges, x_edges), switch_counts(sw['out'], t_edges, x_edges)
    coverage = np.ones_like(T, dtype=bool)
    valid = coverage & (T > 0)
    tot_T, tot_D = domain_totals(seg, t_edges, x_edges)
    f = dict(full_speed=v, full_density=k, full_flow=q, full_distance=D, time_spent=T, vehicle_count=count,
             valid_mask=valid, coverage_mask=coverage, lane_change_in=n_in, lane_change_out=n_out,
             lane_change_source=(n_in - n_out) / A, lane_change_intensity=(n_in + n_out) / A,
             time_edges_s=t_edges, space_edges_m=x_edges, time_s=.5 * (t_edges[1:] + t_edges[:-1]),
             space_m=.5 * (x_edges[1:] + x_edges[:-1]))
    out.mkdir(parents=True, exist_ok=True)
    for name, arr in f.items():
        np.save(out / f'{name}.npy', arr)
    checks = dict(
        q_equals_3p6_k_v=bool(np.allclose(q[valid], 3.6 * k[valid] * v[valid], rtol=1e-12, atol=1e-9)),
        total_time_grid_vs_independent=[float(T.sum()), tot_T, float(abs(T.sum() - tot_T) / tot_T)],
        total_distance_grid_vs_independent=[float(D.sum()), tot_D, float(abs(D.sum() - tot_D) / abs(tot_D))],
        raw_speed_vs_edie_speed_mps=dict(median_abs=float(np.nanmedian(np.abs(raw_v - v))), p99_abs=float(np.nanpercentile(np.abs(raw_v - v), 99)),
                                         note='time-weighted recorded speed vs D/T; diagnostic only'),
        negative_speed_cells=int((v[valid] < 0).sum()), min_speed_mps=float(np.nanmin(v)),
    )
    if not (checks['q_equals_3p6_k_v'] and checks['total_time_grid_vs_independent'][2] < 1e-9
            and checks['total_distance_grid_vs_independent'][2] < 1e-9):
        raise RuntimeError(f'Edie check failed for {campaign} lane {lane} {grid}: {checks}')
    meta = dict(dataset='mitra', campaign=campaign, lane=lane, grid=grid, variant=variant, dx_m=dx, dt_s=dt,
                shape=list(T.shape), axes='(time, space); space = x_long along travel',
                units=dict(full_speed='m/s', full_density='veh/km', full_flow='veh/h', full_distance='veh m',
                           time_spent='veh s', lane_change_source='veh/(m s)', lane_change_intensity='veh/(m s)'),
                domain=dict(x_long_m=[X0, X1], t_s=[T0, T1]), selection_sha256=sha256(SEL_PATH),
                source=sel['data']['hashes'][campaign], tool='tools/mitra_edie.py', tool_sha256=sha256(__file__),
                created=time.strftime('%Y-%m-%dT%H:%M:%S'),
                counts=dict(cells=int(T.size), valid=int(valid.sum()), valid_fraction=float(valid.mean()),
                            empty_covered=int((coverage & (T == 0)).sum()), vehicles=int(len(np.unique(seg['vid']))),
                            lane_changes_in=int(n_in.sum()), lane_changes_out=int(n_out.sum())),
                stats=dict(speed_mps_median=float(np.nanmedian(v)), density_veh_km_median=float(np.median(k[valid])),
                           flow_veh_h_median=float(np.median(q[valid]))),
                checks=checks,
                notes=['Edie fields are aggregated states of a finite space-time region, not a continuous true solution; '
                       'speed is the time-weighted (D/T) mean, not a simple average.'])
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    qa_figure(out, f, f'MiTra {campaign} lane {lane} {grid} ({variant})')
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaigns', nargs='+')
    ap.add_argument('--lanes', nargs='+', type=int)
    ap.add_argument('--grids', nargs='+')
    ap.add_argument('--out', default=str(ROOT / 'data' / 'mitra_edie'))
    a = ap.parse_args()
    sel = json.loads(SEL_PATH.read_text())
    campaigns = a.campaigns or sel['campaigns']
    for c in campaigns:
        tr = load(c, sel)
        jobs = [(sel['primary_lane'], g) for g in sel['grids']['all']]
        jobs = [(l, g) for l, g in jobs if (not a.lanes or l in a.lanes) and (not a.grids or g in a.grids)]
        for lane, grid in jobs:
            out = Path(a.out) / c / f'lane{lane}' / grid
            m = build(tr, c, lane, grid, sel, out)
            print(c, lane, grid, m['counts'], 'neg-speed cells', m['checks']['negative_speed_cells'], flush=True)


if __name__ == '__main__':
    main()
