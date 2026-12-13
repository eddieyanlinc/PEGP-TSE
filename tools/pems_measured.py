import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'pems_raw'
MPH, MILE = .44704, 1609.344
MIN_SPEED_MPH = 5.0
MAX_LANES = 8


def read_raw(path, freeway, direction):
    cols = ['ts', 'st', 'district', 'fwy', 'dir', 'lane_type', 'length', 'samples', 'pct', 'flow', 'occ', 'spd']
    for l in range(MAX_LANES):
        cols += [f's{l}', f'q{l}', f'o{l}', f'v{l}', f'obs{l}']
    df = pd.read_csv(path, header=None, names=cols)
    df = df[(df['fwy'] == freeway) & (df['dir'] == direction) & (df['lane_type'] == 'ML')].copy()
    df['ts'] = pd.to_datetime(df['ts'], format='%m/%d/%Y %H:%M:%S')
    return df


def read_meta(path):
    meta = pd.read_csv(path, sep='\t')
    if meta['ID'].duplicated().any():
        raise ValueError('duplicate station IDs in metadata')
    return meta.set_index('ID')


def station_fields(h, lanes):
    q = np.stack([h[f'q{l}'].to_numpy(float) for l in lanes], 1)
    v = np.stack([h[f'v{l}'].to_numpy(float) for l in lanes], 1)
    total = q.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        v_mph = np.where(total > 0, (q * v).sum(1) / total, v.mean(1))
    q_h = 12 * q.mean(1)
    k = q_h / (3.6 * np.maximum(v_mph, MIN_SPEED_MPH) * MPH)
    return q_h, v_mph * MPH, k


def even_missing(n, count):
    cand = np.arange(1, n - 1)
    if count > len(cand):
        raise ValueError('too many missing stations')
    pos = np.unique(np.round(np.linspace(0, len(cand) - 1, count)).astype(int))
    if len(pos) < count:
        rest = [i for i in range(len(cand)) if i not in set(pos.tolist())]
        pos = np.concatenate([pos, rest[:count - len(pos)]])
    return np.sort(cand[np.sort(pos[:count])])


def lane_subset_check(df, stations, lanes_total, patterns):
    out = []
    for st in stations:
        h = df[df['st'] == st]
        n = lanes_total[st]
        obs = np.stack([h[f'obs{l}'].to_numpy() for l in range(n)], 1)
        h = h[obs.all(1)]
        qf, vf, kf = station_fields(h, range(n))
        pems_speed_err = float(np.abs(vf / MPH - h['spd'].to_numpy()).max())
        for p in patterns.get(n, []):
            qp, vp, kp = station_fields(h, p)
            out.append(dict(station=int(st), lanes=n, subset=list(p), kept_fraction=len(p) / n,
                            speed_mae_mps=float(np.abs(vp - vf).mean()), density_mae_veh_km_lane=float(np.abs(kp - kf).mean()),
                            flow_mae_veh_h_lane=float(np.abs(qp - qf).mean()), pems_avgspeed_max_abs_err_mph=pems_speed_err))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(RAW / 'station_5min' / 'd07_text_station_5min_2019_10_03.txt.gz'))
    ap.add_argument('--meta', default=str(RAW / 'station_metadata' / 'd07_text_meta_2019_06_13.txt'))
    ap.add_argument('--freeway', type=int, default=5)
    ap.add_argument('--direction', default='N')
    ap.add_argument('--pm', default='122.8,131.8')
    ap.add_argument('--min-lane-fraction', type=float, default=.75)
    ap.add_argument('--fractions', default='0.4,0.6,0.8')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--out', default=str(ROOT / 'data' / 'pems'))
    a = ap.parse_args()
    out = Path(a.out)
    (out / 'checks').mkdir(parents=True, exist_ok=True)
    pm_lo, pm_hi = map(float, a.pm.split(','))

    df = read_raw(a.raw, a.freeway, a.direction)
    meta = read_meta(a.meta)
    df = df.join(meta[['Abs_PM', 'Lanes', 'Type', 'Name']], on='st')
    if (df['Type'] != 'ML').any():
        raise ValueError('daily lane type disagrees with metadata')
    df = df[(df['Abs_PM'] >= pm_lo) & (df['Abs_PM'] <= pm_hi)].sort_values(['Abs_PM', 'ts'])
    times = np.sort(df['ts'].unique())
    if len(times) != 288 or df.groupby('st').size().ne(288).any() or df.duplicated(['st', 'ts']).any():
        raise ValueError('expected one row per station and 5-min interval')

    table, lanes_total, measured = [], {}, {}
    for st, h in df.groupby('st', sort=False):
        n = int(h['Lanes'].iloc[0])
        if h[[f'q{l}' for l in range(n)]].isna().any().any() or h[[f'q{l}' for l in range(n, MAX_LANES)]].notna().any().any():
            raise ValueError(f'{st}: lane columns disagree with metadata lane count {n}')
        frac = np.array([h[f'obs{l}'].mean() for l in range(n)])
        use = [l for l in range(n) if frac[l] >= .9]
        lanes_total[st], measured[st] = n, use
        table.append(dict(station=int(st), name=h['Name'].iloc[0], abs_pm=float(h['Abs_PM'].iloc[0]), lanes=n,
                          pct_observed_mean=float(h['pct'].mean()), lane_observed_fraction=[round(float(f), 4) for f in frac],
                          measured_lanes=[l + 1 for l in use], kept=len(use) / n >= a.min_lane_fraction))
    stations = [r['station'] for r in table if r['kept']]
    pm = np.array([r['abs_pm'] for r in table if r['kept']])
    print(f'{len(stations)} of {len(table)} stations kept:', stations)

    nt, nx = len(times), len(stations)
    speed, density, flow = (np.full((nt, nx), np.nan) for _ in range(3))
    pems_speed, pems_density = np.full((nt, nx), np.nan), np.full((nt, nx), np.nan)
    missing = np.zeros((nt, nx), bool)
    for j, st in enumerate(stations):
        h = df[df['st'] == st].set_index('ts').reindex(times).reset_index()
        use = measured[st]
        ok = np.stack([h[f'obs{l}'].to_numpy() == 1 for l in use], 1).all(1)
        ok &= np.stack([np.isfinite(h[f'v{l}'].to_numpy(float)) & np.isfinite(h[f'q{l}'].to_numpy(float)) for l in use], 1).all(1)
        q, v, k = station_fields(h, use)
        missing[:, j] = ~ok
        flow[ok, j], speed[ok, j], density[ok, j] = q[ok], v[ok], k[ok]
        pems_speed[:, j] = h['spd'].to_numpy(float) * MPH
        pems_density[:, j] = 12 * h['flow'].to_numpy(float) / lanes_total[st] / (3.6 * np.maximum(h['spd'], MIN_SPEED_MPH) * MPH)

    full = [st for st in stations if len(measured[st]) == lanes_total[st]]
    patterns = {4: [(0, 1, 3), (0, 2, 3), (2, 3), (0, 2), (1, 3)], 5: [(1, 2, 3, 4), (0, 1, 2, 3), (1, 2), (1,)]}
    subset = lane_subset_check(df, full, lanes_total, patterns)
    pd.DataFrame(subset).to_csv(out / 'checks' / 'lane_subset_error.csv', index=False)
    fin = np.isfinite(speed)
    diff_v = speed[fin] - pems_speed[fin]
    diff_k = density[fin] - pems_density[fin]
    checks = dict(
        q_equals_k_v_max_rel_err=float(np.nanmax(np.abs(flow - 3.6 * density * np.maximum(speed, MIN_SPEED_MPH * MPH)) / flow)),
        corr_density_speed=float(np.corrcoef(density[fin], speed[fin])[0, 1]),
        ranges=dict(speed_mps=[float(np.nanmin(speed)), float(np.nanmax(speed))],
                    density_veh_km_lane=[float(np.nanmin(density)), float(np.nanmax(density))],
                    flow_veh_h_lane=[float(np.nanmin(flow)), float(np.nanmax(flow))]),
        speed_below_5mph_cells=int((speed[fin] < MIN_SPEED_MPH * MPH).sum()),
        missing_cells=int(missing.sum()), missing_times=[str(pd.Timestamp(t)) for t in times[missing.all(1)]],
        missing_by_station={str(st): int(missing[:, j].sum()) for j, st in enumerate(stations)},
        vs_pems_station_values=dict(note='measured lanes only minus PeMS station value (all lanes incl. imputed), per lane',
                                    speed_mae_mps=float(np.abs(diff_v).mean()), density_mae_veh_km_lane=float(np.abs(diff_k).mean()),
                                    by_station={str(st): dict(speed_mae_mps=float(np.nanmean(np.abs(speed[:, j] - pems_speed[:, j]))),
                                                              density_mae=float(np.nanmean(np.abs(density[:, j] - pems_density[:, j]))))
                                                for j, st in enumerate(stations)}),
        lane_subset_error='checks/lane_subset_error.csv')
    pd.DataFrame(table).to_csv(out / 'checks' / 'station_screening.csv', index=False)

    space_m = (pm - pm[0]) * MILE
    time_s = (times - times[0]) / np.timedelta64(1, 's')
    for name, arr in dict(full_speed=speed, full_density=density, full_flow=flow, missing_data_mask=missing,
                          time_s=time_s, space_m=space_m, abs_pm=pm, station_ids=np.array(stations),
                          lanes_total=np.array([lanes_total[s] for s in stations]),
                          lanes_measured=np.array([len(measured[s]) for s in stations]),
                          pems_station_speed=pems_speed, pems_station_density=pems_density).items():
        np.save(out / f'{name}.npy', arr)

    obs_dir = out / 'observations'
    seeds = [int(s) for s in a.seeds.split(',')]
    counts = sorted({int(round(f * nx)) for f in map(float, a.fractions.split(','))})
    interior = np.arange(1, nx - 1)
    cases = {}
    for seed in seeds:
        order = None if seed == 0 else np.random.default_rng(seed).permutation(interior)
        for c in counts:
            miss = even_missing(nx, c) if seed == 0 else np.sort(order[:c])
            seen = np.ones(nx, bool); seen[miss] = False
            d = obs_dir / (f'missing_{c:02d}_stations' + (f'_s{seed}' if seed else ''))
            d.mkdir(parents=True, exist_ok=True)
            ov, ok_ = np.full_like(speed, np.nan), np.full_like(density, np.nan)
            ov[:, seen], ok_[:, seen] = speed[:, seen], density[:, seen]
            test = ~seen[None, :] & ~missing
            np.save(d / 'observed_speed.npy', ov); np.save(d / 'observed_density.npy', ok_)
            np.save(d / 'test_mask.npy', test); np.save(d / 'train_mask.npy', seen[None, :] & ~missing)
            np.save(d / 'observed_station_ids.npy', np.array(stations)[seen])
            np.save(d / 'heldout_station_ids.npy', np.array(stations)[~seen])
            cases[d.name] = dict(missing=c, observed_station_ids=[int(s) for s in np.array(stations)[seen]],
                                 heldout_station_ids=[int(s) for s in np.array(stations)[~seen]], test_cells=int(test.sum()))

    m = dict(dataset='pems', version='measured-lanes',
             source=dict(raw=Path(a.raw).name, meta=Path(a.meta).name, generator='tools/pems_measured.py'),
             district=7, freeway=a.freeway, direction=a.direction, lane_type='ML', abs_pm_range=[pm_lo, pm_hi],
             date=str(pd.Timestamp(times[0]).date()), shape=[nt, nx], axes=['time', 'station'], dt_s=300.0,
             dx_m=float(np.median(np.diff(space_m))), units=dict(speed='m/s', density='veh/km/lane', flow='veh/h/lane'),
             min_lane_fraction=a.min_lane_fraction, min_speed_for_density_mph=MIN_SPEED_MPH,
             stations=[dict(r, space_m=float(space_m[stations.index(r['station'])]) if r['kept'] else None) for r in table],
             kept_station_ids=stations, missing_counts=counts, seeds=seeds, cases=cases, checks=checks)
    (out / 'meta.json').write_text(json.dumps(m, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(checks, indent=1)[:2500])
    print(pd.DataFrame(subset).groupby('kept_fraction')[['speed_mae_mps', 'density_mae_veh_km_lane']].agg(['mean', 'max']).round(2))


if __name__ == '__main__':
    main()
