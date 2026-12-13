import argparse
from pathlib import Path

import numpy as np

from pems_measured import read_meta, read_raw, station_fields

CONGESTED = 16.7


def screen(raw, meta, freeway, direction, pm_lo, pm_hi, min_fraction):
    df = read_raw(raw, freeway, direction).join(meta[['Abs_PM', 'Lanes']], on='st')
    df = df[(df['Abs_PM'] >= pm_lo) & (df['Abs_PM'] <= pm_hi)].sort_values(['Abs_PM', 'ts'])
    speeds, kept, total = [], [], 0
    for st, h in df.groupby('st', sort=False):
        total += 1
        if len(h) != 288 or not np.isfinite(h['Lanes'].iloc[0]):
            continue
        n = int(h['Lanes'].iloc[0])
        frac = np.array([h[f'obs{l}'].mean() for l in range(n)])
        use = [l for l in range(n) if frac[l] >= .9]
        if len(use) / n < min_fraction:
            continue
        obs = np.stack([h[f'obs{l}'].to_numpy() for l in use], 1).astype(bool).all(1)
        _, v, _ = station_fields(h, use)
        speeds.append(np.where(obs, v, np.nan))
        kept.append(int(st))
    if not kept:
        return dict(day=raw.name, stations=total, kept=0)
    v = np.stack(speeds, 1)
    jam = v < CONGESTED
    runs = 0
    for j in range(jam.shape[1]):
        r = 0
        for x in jam[:, j]:
            r = r + 1 if x else 0
            runs = max(runs, r)
    hour = np.arange(288) / 12
    return dict(day=raw.name, stations=total, kept=len(kept), cells=int(np.isfinite(v).sum()), congested=int(jam.sum()),
                congested_pct=100 * jam.sum() / max(np.isfinite(v).sum(), 1), longest_run_min=5 * runs,
                stations_congested=int(jam.any(0).sum()), am=int(jam[(hour >= 5) & (hour < 11)].sum()),
                pm=int(jam[(hour >= 14) & (hour < 20)].sum()), min_speed_kmh=float(np.nanmin(v) * 3.6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--freeway', type=int, default=5)
    ap.add_argument('--direction', default='N')
    ap.add_argument('--pm', default='122.8,131.8')
    ap.add_argument('--min-lane-fraction', type=float, default=.75)
    ap.add_argument('--min-stations', type=int, default=10)
    ap.add_argument('--weekdays', default='Tue,Wed,Thu')
    ap.add_argument('--out')
    a = ap.parse_args()
    pm_lo, pm_hi = map(float, a.pm.split(','))
    meta = read_meta(a.meta)
    rows = [screen(p, meta, a.freeway, a.direction, pm_lo, pm_hi, a.min_lane_fraction)
            for p in sorted(Path(a.raw_dir).glob('d07_text_station_5min_*.txt*'))]
    import re, datetime
    for r in rows:
        y, m, d = map(int, re.search(r'(\d{4})_(\d{2})_(\d{2})', r['day']).groups())
        r['weekday'] = datetime.date(y, m, d).strftime('%a')
    ok = [r for r in rows if r['kept'] >= a.min_stations and r['weekday'] in a.weekdays.split(',')]
    best = max(ok, key=lambda r: (r['congested'], r['kept']))['day'] if ok else None
    head = ['day', 'weekday', 'stations', 'kept', 'cells', 'congested', 'congested_pct', 'longest_run_min', 'stations_congested',
            'am', 'pm', 'min_speed_kmh']
    lines = [f'# PeMS day screening (rule: {a.weekdays} only, kept >= {a.min_stations}, then most congested cells)', '',
             '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        cells = [f'{r[k]:.1f}' if isinstance(r.get(k), float) else str(r.get(k, '')) for k in head]
        lines.append('| ' + ' | '.join(cells) + (' | **chosen**' if r['day'] == best else '') + ' |')
    lines += ['', f'chosen: {best}']
    text = '\n'.join(lines) + '\n'
    Path(a.out or Path(a.raw_dir) / 'screen.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
