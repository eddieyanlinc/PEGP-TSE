import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 25.0
RATES = (10, 20, 30, 40, 50)


def select_domain(df_lanes, target_domain_meters):
    max_time_int = int(df_lanes['time_seconds'].max())
    active = np.zeros(max_time_int + 2, dtype=bool)
    counts = df_lanes.groupby(df_lanes['time_seconds'].astype(int))['id'].nunique()
    active[counts.index] = counts > 0
    max_len = current_len = 0
    best_start = current_start = -1
    for t in range(len(active)):
        if active[t]:
            if current_len == 0:
                current_start = t
            current_len += 1
        else:
            if current_len > max_len:
                max_len, best_start = current_len, current_start
            current_len = 0
    if current_len > max_len:
        max_len, best_start = current_len, current_start
    start_time, duration = float(best_start), max_len
    in_time = df_lanes[(df_lanes['time_seconds'] >= start_time) & (df_lanes['time_seconds'] < start_time + duration)]
    xs = in_time['x'].sort_values().to_numpy()
    max_points, start_space, left = 0, xs[0], 0
    for right in range(len(xs)):
        while xs[right] - xs[left] > target_domain_meters:
            left += 1
        if right - left + 1 > max_points:
            max_points, start_space = right - left + 1, xs[left]
    return start_time, duration, float(start_space)


def edie(i, j, v, shape, area):
    time_spent = np.zeros(shape)
    distance = np.zeros(shape)
    np.add.at(time_spent, (i, j), 1 / FPS)
    np.add.at(distance, (i, j), v / FPS)
    with np.errstate(invalid='ignore', divide='ignore'):
        speed = np.where(time_spent > 0, distance / time_spent, np.nan)
    return time_spent / area * 1000, distance / area * 3600, speed, time_spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracks', default='data/raw/highd/25_tracks.csv')
    ap.add_argument('--lane', type=int, default=4)
    ap.add_argument('--length', type=float, default=400.)
    ap.add_argument('--dx', type=float, default=20.)
    ap.add_argument('--dt', type=float, default=10.)
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = Path(args.out or f'data/highd_edie_{args.dx:g}m{args.dt:g}s')

    df = pd.read_csv(args.tracks, usecols=['frame', 'id', 'x', 'width', 'xVelocity', 'laneId'])
    df['time_seconds'] = df['frame'] / FPS
    lane = df[df['laneId'] == args.lane].copy()
    start_time, duration, start_space = select_domain(lane, args.length)
    x_end = start_space + args.length

    sign = -1.0 if lane['xVelocity'].mean() < 0 else 1.0
    centre = lane['x'].to_numpy() + lane['width'].to_numpy() / 2
    s = (x_end - centre) if sign < 0 else (centre - start_space)
    t = lane['time_seconds'].to_numpy() - start_time
    v = sign * lane['xVelocity'].to_numpy()

    nt, nx = int(np.ceil(duration / args.dt)), int(round(args.length / args.dx))
    i = np.floor(t / args.dt).astype(int)
    j = np.floor(s / args.dx).astype(int)
    keep = (i >= 0) & (i < nt) & (j >= 0) & (j < nx) & (t < duration)
    durations = np.minimum(args.dt, duration - args.dt * np.arange(nt))
    area = durations[:, None] * args.dx
    density, flow, speed, time_spent = edie(i[keep], j[keep], v[keep], (nt, nx), area)

    ids = lane['id'].to_numpy()[keep]
    ii, jj, vv = i[keep], j[keep], v[keep]
    vehicles = np.zeros((nt, nx), dtype=int)
    cell_vehicle = pd.DataFrame(dict(i=ii, j=jj, id=ids)).drop_duplicates()
    np.add.at(vehicles, (cell_vehicle['i'].to_numpy(), cell_vehicle['j'].to_numpy()), 1)

    out.mkdir(parents=True, exist_ok=True)
    (out / 'observations').mkdir(exist_ok=True)
    np.save(out / 'full_speed.npy', speed)
    np.save(out / 'full_density.npy', density)
    np.save(out / 'full_flow.npy', flow)
    np.save(out / 'time_spent.npy', time_spent)
    np.save(out / 'vehicle_count.npy', vehicles)
    np.save(out / 'time_s.npy', start_time + args.dt * np.arange(nt) + durations / 2 - start_time)
    np.save(out / 'space_m.npy', args.dx * (np.arange(nx) + .5))

    seeds = [int(v) for v in args.seeds.split(',')]
    obs_summary = {}
    for seed, rate in [(seed, rate) for seed in seeds for rate in RATES]:
        order = np.random.default_rng(seed).permutation(np.unique(ids))
        probes = order[:max(1, int(round(len(order) * rate / 100)))]
        is_probe = np.isin(ids, probes)
        visited = np.zeros((nt, nx), dtype=bool)
        visited[ii[is_probe], jj[is_probe]] = True
        cell_speed = np.where(visited, speed, np.nan)
        cell_density = np.where(visited, density, np.nan)
        tag = f'{rate:02d}pct' + (f'_s{seed}' if seed else '')
        np.save(out / 'observations' / f'observed_speed_{tag}.npy', cell_speed)
        np.save(out / 'observations' / f'observed_density_{tag}.npy', cell_density)
        np.save(out / 'observations' / f'probe_ids_{tag}.npy', probes)
        obs_summary[tag] = dict(probe_vehicles=int(len(probes)))

    meta = dict(source=str(args.tracks), recording=25, lane=args.lane, start_time_s=start_time, duration_s=duration,
                x_start=start_space, x_end=x_end, length_m=args.length, dx_m=args.dx, dt_s=args.dt,
                last_row_duration_s=float(durations[-1]), shape=[nt, nx],
                axes=['time', 'space along travel direction (s increases downstream)'],
                flipped_from_raw_x=bool(sign < 0), position='vehicle centre (x + width/2)',
                definitions=dict(density='Edie: total time spent / (dx * dt), veh/km',
                                 flow='Edie: total distance travelled / (dx * dt), veh/h',
                                 speed='Edie: flow / density = distance / time, m/s'),
                vehicles=int(len(np.unique(ids))), empty_cells=int((time_spent == 0).sum()),
                vehicles_per_cell=dict(mean=float(vehicles.mean()), median=float(np.median(vehicles)), min=int(vehicles.min())),
                seeds=seeds, nested_rates=list(RATES), observations=obs_summary,
                stats=dict(speed_mean=float(np.nanmean(speed)), density_mean=float(density.mean()),
                           flow_mean=float(flow.mean())))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    pd.DataFrame(dict(id=ids, t=t[keep], s=s[keep], v=vv)).to_csv(
        out / 'lane_samples.csv.gz', index=False, compression='gzip')
    print(json.dumps({k: meta[k] for k in ('shape', 'last_row_duration_s', 'vehicles', 'empty_cells',
                                           'vehicles_per_cell', 'stats', 'observations')}, indent=1))


if __name__ == '__main__':
    main()
