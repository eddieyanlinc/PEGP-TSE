import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FT = 0.3048
RATES = (10, 20, 30, 40, 50)
VEH_BASE = 100_000
NUMERIC = dict(Vehicle_ID='int64', Frame_ID='int64', Global_Time='int64', Lane_ID='int64',
               Local_X='float64', Local_Y='float64', v_Vel='float64', v_Acc='float64',
               v_length='float64', Space_Headway='float64')


def file_md5(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def read_us101(raw, location='us-101', chunksize=1_000_000):
    parts = []
    for chunk in pd.read_csv(raw, dtype=str, keep_default_na=False, chunksize=chunksize):
        chunk = chunk[chunk['Location'] == location]
        if not len(chunk):
            continue
        out = pd.DataFrame({c: pd.to_numeric(chunk[c]).astype(t) for c, t in NUMERIC.items()})
        out['row_hash'] = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def split_periods_and_dedup(df, expected_periods=3, examples=10):
    df = df.copy()
    origin = df['Global_Time'] - 100 * df['Frame_ID']
    origins = np.sort(origin.unique())
    if len(origins) != expected_periods:
        raise SystemExit(f'expected {expected_periods} period origins, found {len(origins)}: {origins[:20]}')
    df['period'] = np.searchsorted(origins, origin.to_numpy()) + 1
    key = ['period', 'Vehicle_ID', 'Frame_ID']
    n_raw = len(df)
    dup_key_rows = int(df.duplicated(key).sum())
    df = df.drop_duplicates(key + ['row_hash'])
    exact_removed = n_raw - len(df)
    conflict_mask = df.duplicated(key, keep=False)
    conflicts = df[conflict_mask].sort_values(key)
    report = dict(rows_raw=n_raw, duplicate_key_rows=dup_key_rows, exact_duplicate_rows_removed=int(exact_removed),
                  conflicting_duplicate_keys=int(conflicts[key].drop_duplicates().shape[0]),
                  conflicting_duplicate_rows=int(len(conflicts)))
    if len(conflicts):
        cols = [c for c in NUMERIC if c not in key]
        differing = {c: int(conflicts.groupby(key)[c].nunique().gt(1).sum()) for c in cols}
        report['conflict_fields_differing_keys'] = differing
        report['conflict_examples'] = conflicts.head(examples).drop(columns='row_hash').to_dict('records')
    df = df.sort_values(key, kind='stable').reset_index(drop=True)
    df['veh'] = df['period'] * VEH_BASE + df['Vehicle_ID']

    if not len(conflicts):
        same = df['veh'].to_numpy()[1:] == df['veh'].to_numpy()[:-1]
        dframe = np.diff(df['Frame_ID'].to_numpy())[same]
        dtime = np.diff(df['Global_Time'].to_numpy())[same]
        if not ((dframe > 0).all() and (dtime > 0).all()):
            raise SystemExit('frames or Global_Time not strictly increasing within a vehicle')
        if not (df['Global_Time'] == origins[df['period'] - 1] + 100 * df['Frame_ID']).all():
            raise SystemExit('Global_Time != origin + 100 * Frame_ID')
        gap = np.zeros(len(df), dtype=bool)
        gap[1:][same] = dframe > 1
        report['nonconsecutive_frame_count'] = int(gap.sum())
        report['vehicles_with_gaps'] = int(df.loc[gap, 'veh'].nunique())
        report['missing_frames_total'] = int((dframe[dframe > 1] - 1).sum())
    periods = []
    for p, g in df.groupby('period'):
        periods.append(dict(period=f'P{p}', origin_ms=int(origins[p - 1]), start_ms=int(g['Global_Time'].min()),
                            end_ms=int(g['Global_Time'].max()),
                            duration_s=(int(g['Global_Time'].max()) - int(g['Global_Time'].min())) / 1000,
                            rows=int(len(g)), rows_lane2=int((g['Lane_ID'] == 2).sum()),
                            vehicles=int(g['Vehicle_ID'].nunique())))
    report['periods'] = periods
    return df, report, conflicts


def isotonic_positions(df):
    from sklearn.isotonic import IsotonicRegression
    x = df['x'].to_numpy()
    veh, frame = df['veh'].to_numpy(), df['Frame_ID'].to_numpy()
    new_run = np.ones(len(df), dtype=bool)
    new_run[1:] = (veh[1:] != veh[:-1]) | (np.diff(frame) != 1)
    run = np.cumsum(new_run)
    out = x.copy()
    starts = np.flatnonzero(new_run)
    ends = np.append(starts[1:], len(x))
    iso = IsotonicRegression(increasing=True)
    for a, b in zip(starts, ends):
        seg = x[a:b]
        if b - a > 1 and (np.diff(seg) < 0).any():
            out[a:b] = iso.fit_transform(np.arange(b - a), seg)
    return out, run


def build_segments(df, t_ref_ms, x_col='x'):
    veh, frame = df['veh'].to_numpy(), df['Frame_ID'].to_numpy()
    same = veh[1:] == veh[:-1]
    dframe = np.diff(frame)
    t = (df['Global_Time'].to_numpy() - t_ref_ms) / 1000.0
    x = df[x_col].to_numpy()
    lane = df['Lane_ID'].to_numpy()
    vvel = df['v_Vel'].to_numpy() * FT

    def table(sel):
        a = np.flatnonzero(sel)
        b = a + 1
        return pd.DataFrame(dict(veh=veh[a], period=df['period'].to_numpy()[a], Vehicle_ID=df['Vehicle_ID'].to_numpy()[a],
                                 frame0=frame[a], frame1=frame[b], t0=t[a], t1=t[b], x0=x[a], x1=x[b],
                                 lane0=lane[a], lane1=lane[b], vvel0=vvel[a], vvel1=vvel[b]))
    return table(same & (dframe == 1)), table(same & (dframe > 1))


def clip_segments(seg, lane, x_lo, x_hi, t_lo, t_hi):
    t0, t1, x0, x1 = (seg[c].to_numpy() for c in ('t0', 't1', 'x0', 'x1'))
    in0, in1 = seg['lane0'].to_numpy() == lane, seg['lane1'].to_numpy() == lane
    la = np.where(~in0 & in1, 0.5, 0.0)
    lb = np.where(in0 & ~in1, 0.5, 1.0)
    keep = in0 | in1
    dtt = t1 - t0
    la = np.maximum(la, (np.asarray(t_lo) - t0) / dtt)
    lb = np.minimum(lb, (np.asarray(t_hi) - t0) / dtt)
    dxx = x1 - x0
    moving = dxx != 0
    with np.errstate(divide='ignore', invalid='ignore'):
        l1, l2 = (x_lo - x0) / dxx, (x_hi - x0) / dxx
    la = np.where(moving, np.maximum(la, np.minimum(l1, l2)), la)
    lb = np.where(moving, np.minimum(lb, np.maximum(l1, l2)), lb)
    keep &= np.where(moving, True, (x0 >= x_lo) & (x0 < x_hi))
    keep &= lb > la
    out = seg.loc[keep].copy()
    la, lb = la[keep], lb[keep]
    out['la'], out['lb'] = la, lb
    out['ta'] = out['t0'] + la * (out['t1'] - out['t0'])
    out['tb'] = out['t0'] + lb * (out['t1'] - out['t0'])
    out['xa'] = out['x0'] + la * (out['x1'] - out['x0'])
    out['xb'] = out['x0'] + lb * (out['x1'] - out['x0'])
    return out.reset_index(drop=True)


def _boundary_cuts(lo, hi, step, origin):
    m_lo = np.floor((lo - origin) / step).astype(np.int64) + 1
    m_hi = np.ceil((hi - origin) / step).astype(np.int64) - 1
    n = np.maximum(m_hi - m_lo + 1, 0)
    idx = np.repeat(np.arange(len(lo)), n)
    offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return idx, origin + (m_lo[idx] + offset) * step


def edie_integrate(clipped, dt, nt, x_start, dx, nx, displacement='signed'):
    ta, tb, xa, xb = (clipped[c].to_numpy() for c in ('ta', 'tb', 'xa', 'xb'))
    n = len(ta)
    it, tcut = _boundary_cuts(ta, tb, dt, 0.0)
    ix, xcut = _boundary_cuts(np.minimum(xa, xb), np.maximum(xa, xb), dx, x_start)
    lam_t = (tcut - ta[it]) / (tb[it] - ta[it])
    lam_x = (xcut - xa[ix]) / (xb[ix] - xa[ix])
    idx = np.concatenate([np.arange(n), np.arange(n), it, ix])
    lam = np.concatenate([np.zeros(n), np.ones(n), lam_t, lam_x])
    ok = (lam >= 0) & (lam <= 1)
    idx, lam = idx[ok], lam[ok]
    order = np.lexsort((lam, idx))
    idx, lam = idx[order], lam[order]
    same = idx[1:] == idx[:-1]
    a, b, s = lam[:-1][same], lam[1:][same], idx[:-1][same]
    pos = b > a
    a, b, s = a[pos], b[pos], s[pos]
    mid = (a + b) / 2
    tm = ta[s] + mid * (tb[s] - ta[s])
    xm = xa[s] + mid * (xb[s] - xa[s])
    i = np.floor(tm / dt).astype(np.int64)
    j = np.floor((xm - x_start) / dx).astype(np.int64)
    if not ((i >= 0) & (i < nt) & (j >= 0) & (j < nx)).all():
        raise AssertionError('sub-segment outside the grid; clipping and grid disagree')
    dT = (b - a) * (tb[s] - ta[s])
    dxs = xb[s] - xa[s]
    dD = (b - a) * (np.maximum(dxs, 0) if displacement == 'clipped' else dxs)
    src = clipped.iloc[s]
    lam_g = src['la'].to_numpy() + mid * (src['lb'].to_numpy() - src['la'].to_numpy())
    sub = pd.DataFrame(dict(period=src['period'].to_numpy(), Vehicle_ID=src['Vehicle_ID'].to_numpy(),
                            veh=src['veh'].to_numpy(), i=i, j=j, dT=dT, dD=dD,
                            t_start=ta[s] + a * (tb[s] - ta[s]), t_end=ta[s] + b * (tb[s] - ta[s]),
                            x_start=xa[s] + a * (xb[s] - xa[s]), x_end=xa[s] + b * (xb[s] - xa[s]),
                            frame0=src['frame0'].to_numpy(),
                            vvel=src['vvel0'].to_numpy() + lam_g * (src['vvel1'].to_numpy() - src['vvel0'].to_numpy())))
    return sub


def fields(sub, nt, nx, area):
    T, D, cnt = np.zeros((nt, nx)), np.zeros((nt, nx)), np.zeros((nt, nx), dtype=int)
    np.add.at(T, (sub['i'], sub['j']), sub['dT'])
    np.add.at(D, (sub['i'], sub['j']), sub['dD'])
    cv = sub[['i', 'j', 'veh']].drop_duplicates()
    np.add.at(cnt, (cv['i'], cv['j']), 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(T > 0, D / T, np.nan)
    return dict(time_spent=T, distance=D, density=T / area * 1000, flow=D / area * 3600, speed=v, vehicle_count=cnt)


def grid_fields(seg, lane, x_start, dx, nx, t_lo, t_hi, dt, nt, t_end, displacement='signed'):
    clipped = clip_segments(seg, lane, x_start, x_start + dx * nx, np.maximum(t_lo, 0), np.minimum(t_hi, t_end))
    sub = edie_integrate(clipped, dt, nt, x_start, dx, nx, displacement)
    durations = np.minimum(dt, t_end - dt * np.arange(nt))
    f = fields(sub, nt, nx, durations[:, None] * dx)
    return f, sub, clipped


def cell_variation(field):
    d = np.concatenate([np.abs(np.diff(field, axis=0)).ravel(), np.abs(np.diff(field, axis=1)).ravel()])
    return float(np.nanmean(d))


def compare(a, b):
    d = a - b
    ok = np.isfinite(d)
    return dict(mae=float(np.abs(d[ok]).mean()) if ok.any() else None, max=float(np.abs(d[ok]).max()) if ok.any() else None,
                cells=int(ok.sum()), variation=cell_variation(a))


def crossings(df, line):
    x, v, t, ln = df['x'].to_numpy(), df['veh'].to_numpy(), df['t'].to_numpy(), df['Lane_ID'].to_numpy()
    a = np.flatnonzero((v[1:] == v[:-1]) & (x[:-1] < line) & (x[1:] >= line))
    tc = t[a] + (line - x[a]) / (x[a + 1] - x[a]) * (t[a + 1] - t[a])
    return pd.DataFrame(dict(veh=v[a], period=v[a] // VEH_BASE, t=tc, lane=ln[a])).sort_values(['lane', 't'])


def body_overlaps(df, step_ms=500, chunk_ms=20_000):
    s = df.loc[df['Global_Time'] % step_ms == 0, ['Global_Time', 'Lane_ID', 'veh', 'period', 'x', 'Local_X', 'v_length']]
    res = []
    for _, c in s.groupby(s['Global_Time'] // chunk_ms):
        m = c.merge(c, on=['Global_Time', 'Lane_ID'])
        m = m[m['veh_x'] < m['veh_y']]
        dxx = m['x_x'] - m['x_y']
        lead = np.where(dxx > 0, m['v_length_x'], m['v_length_y']) * FT
        res.append(m.loc[(dxx.abs() < lead) & ((m['Local_X_x'] - m['Local_X_y']).abs() < 6), ['veh_x', 'veh_y', 'period_x', 'period_y']])
    m = pd.concat(res)
    g = m.groupby(['veh_x', 'veh_y']).agg(instants=('period_x', 'size'), period_a=('period_x', 'first'),
                                          period_b=('period_y', 'first')).reset_index()
    g['seconds'] = g['instants'] * step_ms / 1000
    return g.rename(columns={'veh_x': 'veh_a', 'veh_y': 'veh_b'})


def match_duplicates(ov):
    within = ov[ov['period_a'] == ov['period_b']]
    thr = float(within['seconds'].max()) if len(within) else 0.0
    cand = ov[(ov['period_a'] != ov['period_b']) & (ov['seconds'] > thr)].sort_values('seconds', ascending=False)
    used_a, used_b, rows = set(), set(), []
    for r in cand.itertuples():
        if r.veh_a not in used_a and r.veh_b not in used_b:
            used_a.add(r.veh_a); used_b.add(r.veh_b); rows.append(r.Index)
    return cand.loc[rows].reset_index(drop=True), thr, within


def complete_window(df, x_in, x_out, dt, lanes=(1, 2, 3, 4, 5)):
    """Time range (s, from df['t']) in which every vehicle in [x_in, x_out) on the mainline was recorded.

    Start: a recording period tracks only vehicles that enter after it starts, so vehicles already on the road
    are missing until they leave; they are ahead of the first recorded entrant of their lane, so the window starts
    when the first entrant of every mainline lane has passed x_out. End: after the last recorded entry at x_in of
    any lane, later entrants are missing, so the window ends at the earliest such last entry. Both are rounded
    inwards to multiples of dt."""
    ci, co = crossings(df, x_in), crossings(df, x_out)
    first_p, last_p = df['period'].min(), df['period'].max()
    first = ci[(ci['period'] == first_p) & ci['lane'].isin(lanes)].sort_values('t').groupby('lane').head(1)
    first = first.merge(co[['veh', 't']], on='veh', suffixes=('_in', '_out'))
    last = ci[(ci['period'] == last_p) & ci['lane'].isin(lanes)].groupby('lane')['t'].max()
    warm, drain = float(first['t_out'].max()), float(last.min())
    start, end = dt * np.ceil(warm / dt), dt * np.floor(drain / dt)
    info = dict(rule=complete_window.__doc__.split('\n\n')[1].strip().replace('\n    ', ' '),
                first_entrants={int(r.lane): dict(veh=int(r.veh), t_in=round(r.t_in, 2), t_out=round(r.t_out, 2))
                                for r in first.itertuples()},
                last_entry_by_lane={int(k): round(v, 2) for k, v in last.items()},
                warmup_end_s=warm, drain_start_s=drain, start_s=float(start), end_s=float(end))
    return float(start), float(end), info


def handover_check(df, dropped, k, P, lines, lane, x_lo, x_hi, margin_s=60):
    w0, w1 = P[k]['start_ms'], P[k - 1]['end_ms']
    lo, hi = w0 - 1000 * margin_s, w1 + 1000 * margin_s
    s = df[(df['period'].isin([k, k + 1])) & (df['Global_Time'] >= lo) & (df['Global_Time'] <= hi)]
    keep = ~s['veh'].isin(dropped)
    res = dict(overlap_window_ms=[w0, w1], overlap_s=(w1 - w0) / 1000, duplicates_removed=int(s.loc[~keep, 'veh'].nunique()))
    at = s[(s['Global_Time'] - lo) % 1000 == 0]
    at = at[(at['Lane_ID'] == lane) & (at['x'] >= x_lo) & (at['x'] < x_hi)]
    cnt = pd.DataFrame({f'P{k}': at[at['period'] == k].groupby('Global_Time')['veh'].nunique(),
                        f'P{k + 1}': at[at['period'] == k + 1].groupby('Global_Time')['veh'].nunique(),
                        'union': at[~at['veh'].isin(dropped)].groupby('Global_Time')['veh'].nunique()}).fillna(0)
    cnt.index = (cnt.index - w0) / 1000
    inside = (cnt.index >= 0) & (cnt.index <= (w1 - w0) / 1000)
    res['lane_vehicle_count'] = dict(mean_in_overlap={c: float(cnt.loc[inside, c].mean()) for c in cnt},
                                     union_mean_before=float(cnt.loc[cnt.index < 0, 'union'].mean()),
                                     union_mean_after=float(cnt.loc[cnt.index > (w1 - w0) / 1000, 'union'].mean()))
    res['_counts'] = cnt
    ref = crossings(df[df['period'].isin([k, k + 1])], lines[0])
    res['lines'] = {}
    for line in lines:
        c = crossings(s, line)
        c['h'] = c.groupby('lane')['t'].diff()
        within = crossings(df[df['period'] == k], line)
        hw = within.groupby('lane')['t'].diff().dropna()
        out = dict(within_period_headway_q001=float(hw.quantile(.001)), within_period_headway_q01=float(hw.quantile(.01)))
        for name, sel in (('before_dedup', c), ('after_dedup', c[~c['veh'].isin(dropped)])):
            sel = sel.copy()
            sel['h'] = sel.groupby('lane')['t'].diff()
            prev = sel.groupby('lane')['period'].shift()
            mixed = prev.notna() & (prev != sel['period'])
            out[name] = dict(cross_period_transitions=int(mixed.sum()),
                             cross_period_headways_s=np.round(np.sort(sel.loc[mixed, 'h'].to_numpy()), 2).tolist(),
                             headways_below_within_q001=int((sel['h'] < out['within_period_headway_q001']).sum()),
                             lane_sequences={int(l): ''.join(str(p) for p in g.loc[(g['t'] >= (w0 - P[0]['start_ms']) / 1000 - 30)
                                                                                    & (g['t'] <= (w1 - P[0]['start_ms']) / 1000 + 30), 'period'])
                                             for l, g in sel.groupby('lane')})
        u = c[~c['veh'].isin(dropped)]
        b = (u['t'] // 30 * 30).astype(int)
        out['union_crossings_per_30s'] = {int(key): int(v) for key, v in b.value_counts().sort_index().items()}
        res['lines'][f'x{line:g}'] = out
    del ref
    return res


def overlap_comparison(df, seg_all, report, k, lane, x_start, dx, nx, t_ref_ms):
    from scipy.optimize import linear_sum_assignment
    pk, pn = report['periods'][k - 1], report['periods'][k]
    w0, w1 = pn['start_ms'], pk['end_ms']
    x_end = x_start + dx * nx
    res = dict(window_ms=[w0, w1], window_s=(w1 - w0) / 1000)
    instants = np.arange(w0, w1 + 1, 1000)
    at = df[df['Global_Time'].isin(instants) & (df['Lane_ID'] == lane) & (df['x'] >= x_start) & (df['x'] < x_end)]
    counts, diffs, matched, total = [], [], 0, 0
    for tms in instants:
        xa = np.sort(at.loc[(at['Global_Time'] == tms) & (at['period'] == k), 'x'].to_numpy())
        xb = np.sort(at.loc[(at['Global_Time'] == tms) & (at['period'] == k + 1), 'x'].to_numpy())
        counts.append((len(xa), len(xb)))
        total += max(len(xa), len(xb))
        if len(xa) and len(xb):
            r, c = linear_sum_assignment(np.abs(xa[:, None] - xb[None, :]))
            d = np.abs(xa[r] - xb[c])
            good = d <= 5.0
            matched += int(good.sum())
            diffs.extend(d[good].tolist())
    counts = np.array(counts)
    cd = counts[:, 0] - counts[:, 1]
    diffs = np.array(diffs)
    res['vehicle_count'] = dict(instants=int(len(instants)), mean_Pk=float(counts[:, 0].mean()),
                                mean_Pk1=float(counts[:, 1].mean()), mean_abs_diff=float(np.abs(cd).mean()),
                                max_abs_diff=int(np.abs(cd).max()), share_within_1=float((np.abs(cd) <= 1).mean()))
    res['position_match'] = dict(rule='per instant, one-to-one nearest assignment (Hungarian on |dx|), matched if |dx| <= 5 m',
                                 matched_fraction=matched / total if total else None,
                                 dx_median_m=float(np.median(diffs)) if len(diffs) else None,
                                 dx_p95_m=float(np.percentile(diffs, 95)) if len(diffs) else None,
                                 dx_max_m=float(diffs.max()) if len(diffs) else None)
    t0 = (w0 - t_ref_ms) / 1000
    shifted = seg_all.copy()
    shifted[['t0', 't1']] -= t0
    t_end = (w1 - w0) / 1000
    grids = {}
    for name, step in (('grid_20m_10s', 10.0), ('grid_20m_1s', 1.0)):
        nt = int(np.floor(t_end / step))
        te = nt * step
        out = {}
        f = {}
        for p in (k, k + 1):
            s = shifted[shifted['period'] == p]
            f[p], _, _ = grid_fields(s, lane, x_start, dx, nx, 0.0, te, step, nt, te)
        for fld in ('density', 'speed', 'flow'):
            out[fld] = compare(f[k][fld], f[k + 1][fld])
        out['rows'] = nt
        grids[name] = out
        if name == 'grid_20m_10s':
            res['_fields'] = f
    res.update(grids)
    return res


def negative_displacement_report(seg_all, clipped):
    def stats(s):
        dxs = (s['x1'] - s['x0']).to_numpy() if 'xb' not in s else (s['xb'] - s['xa']).to_numpy()
        dminus, dplus = float(np.maximum(-dxs, 0).sum()), float(np.maximum(dxs, 0).sum())
        return dict(segments=int(len(dxs)), r_count=float((dxs < 0).mean()), D_minus_m=dminus, D_plus_m=dplus,
                    r_distance=dminus / dplus, min_dx_m=float(dxs.min()))
    return dict(all_lanes=stats(seg_all), lane2_domain=stats(clipped))


def sample_probes(sub, f, seeds, nt, nx, out):
    ids = np.unique(sub['veh'])
    i, j, veh = sub['i'].to_numpy(), sub['j'].to_numpy(), sub['veh'].to_numpy()
    summary = {}
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(ids)
        for rate in RATES:
            probes = order[:max(1, int(round(len(order) * rate / 100)))]
            isp = np.isin(veh, probes)
            visited = np.zeros((nt, nx), dtype=bool)
            visited[i[isp], j[isp]] = True
            cell_speed = np.where(visited, f['speed'], np.nan)
            cell_density = np.where(visited, f['density'], np.nan)
            tag = f'{rate:02d}pct' + (f'_s{seed}' if seed else '')
            o = out / 'observations'
            np.save(o / f'observed_speed_{tag}.npy', cell_speed)
            np.save(o / f'observed_density_{tag}.npy', cell_density)
            np.save(o / f'probe_ids_{tag}.npy', probes)
            summary[tag] = dict(probe_vehicles=int(len(probes)))
    return summary


def plot_fields(f, dt, dx, x_start, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    nt, nx = f['speed'].shape
    ext = [0, nt * dt, x_start, x_start + nx * dx]
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for a, (name, key, cmap, unit) in zip(ax, (('speed', 'speed', 'RdYlGn', 'm/s'), ('density', 'density', 'viridis', 'veh/km'))):
        im = a.imshow(f[key].T, origin='lower', aspect='auto', extent=ext, cmap=cmap, interpolation='nearest')
        fig.colorbar(im, ax=a, label=f'{name} ({unit})')
        a.set_ylabel('x (m)')
    ax[-1].set_xlabel('t (s)')
    ax[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_fd(f, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ok = f['time_spent'] > 0
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(f['density'][ok], f['flow'][ok], s=3, alpha=.4)
    ax[0].set_xlabel('k (veh/km)'); ax[0].set_ylabel('q (veh/h)')
    ax[1].scatter(f['density'][ok], f['speed'][ok], s=3, alpha=.4)
    ax[1].set_xlabel('k (veh/km)'); ax[1].set_ylabel('v (m/s)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_overlap(res, k, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = res['overlap_comparison']['_fields']
    cnt = res['_counts']
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for c in cnt:
        ax[0].plot(cnt.index, cnt[c], label=c, lw=1.5 if c == 'union' else 1)
    ax[0].axvspan(0, res['overlap_s'], color='0.9')
    ax[0].set_xlabel(f's from start of P{k + 1}'); ax[0].set_ylabel('lane-2 vehicles in domain'); ax[0].legend()
    for a, fld in zip(ax[1:], ('density', 'speed', 'flow')):
        x, y = f[k][fld].ravel(), f[k + 1][fld].ravel()
        a.scatter(x, y, s=5)
        lim = [np.nanmin([x, y]), np.nanmax([x, y])]
        a.plot(lim, lim, 'k--', lw=.8)
        a.set_xlabel(f'P{k} alone: {fld}'); a.set_ylabel(f'P{k + 1} alone: {fld}')
    fig.suptitle(f'Hand-off P{k}/P{k + 1} (shaded: overlap). Right: cell comparison, 20 m x 10 s, lane 2')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_displacement(fs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
    for r, other in enumerate(('clipped', 'monotonic')):
        for c, fld in enumerate(('speed', 'flow')):
            im = ax[r, c].imshow((fs[other][fld] - fs['signed'][fld]).T, origin='lower', aspect='auto',
                                 cmap='RdBu', interpolation='nearest')
            fig.colorbar(im, ax=ax[r, c])
            ax[r, c].set_title(f'{fld}: {other} - signed')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith('_')}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def detection_zone(df, lanes=(1, 2, 3, 4, 5)):
    info = df.groupby('veh').agg(period=('period', 'first'), x_first=('x', 'first'), x_last=('x', 'last'),
                                 lane_first=('Lane_ID', 'first'), lane_last=('Lane_ID', 'last'))
    out = {}
    for p, g in info.groupby('period'):
        a, b = g.loc[g['lane_first'].isin(lanes), 'x_first'], g.loc[g['lane_last'].isin(lanes), 'x_last']
        out[f'P{p}'] = dict(first_x_q50=float(a.quantile(.5)), first_x_q99=float(a.quantile(.99)),
                            last_x_q01=float(b.quantile(.01)), last_x_q50=float(b.quantile(.5)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data/ngsim_raw/Next_Generation_Simulation__NGSIM__Vehicle_Trajectories_and_Supporting_Data.csv')
    ap.add_argument('--cache', default=None)
    ap.add_argument('--location', default='us-101')
    ap.add_argument('--lane', type=int, default=2)
    ap.add_argument('--dx', type=float, default=20.)
    ap.add_argument('--dt', type=float, default=10.)
    ap.add_argument('--x-range', default='40,640')
    ap.add_argument('--periods', default='stitched')
    ap.add_argument('--displacement', default='signed', choices=('signed', 'clipped', 'monotonic'))
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = Path(args.out or ('data/ngsim_us101_edie_20m10s' if args.periods == 'stitched'
                            else f'data/ngsim_us101_{args.periods}_edie_{args.dx:g}m{args.dt:g}s'))
    for d in ('checks', 'figs') + (() if args.check_only else ('observations',)):
        (out / d).mkdir(parents=True, exist_ok=True)
    x_lo, x_hi = (float(v) for v in args.x_range.split(','))
    nx = int(round((x_hi - x_lo) / args.dx))
    assert abs(x_lo + nx * args.dx - x_hi) < 1e-9, 'x range must be a whole number of cells'

    if args.cache and Path(args.cache).exists():
        raw_df = pd.read_pickle(args.cache)
    else:
        raw_df = read_us101(args.raw, args.location)
        if args.cache:
            raw_df.to_pickle(args.cache)
    df, dup, conflicts = split_periods_and_dedup(raw_df)
    del raw_df
    (out / 'checks' / 'duplicates.json').write_text(json.dumps(jsonable(dup), indent=1, default=str))
    print(json.dumps(jsonable({k: v for k, v in dup.items() if k != 'conflict_examples'}), indent=1))
    if dup['conflicting_duplicate_rows']:
        conflicts.to_csv(out / 'checks' / 'conflicting_rows.csv', index=False)
        raise SystemExit('Conflicting duplicate records found: stopping. See checks/duplicates.json.')
    df['x'] = df['Local_Y'] * FT
    P = dup['periods']
    df['t'] = (df['Global_Time'] - P[0]['start_ms']) / 1000
    zone = detection_zone(df)
    (out / 'checks' / 'detection_zone.json').write_text(json.dumps(zone, indent=1))
    print('detection zone:', json.dumps(zone))

    ov = body_overlaps(df)
    pairs, thr, within = match_duplicates(ov)
    dropped = set(pairs['veh_b'])
    xdup = dict(rule='bodies overlap (same lane and instant, front-to-front distance < leader length, lateral < 6 ft), '
                     'sampled every 0.5 s; cross-period pair is one vehicle if the overlap lasts longer than the longest '
                     'within-period overlap; one-to-one, longest first; the later-period copy is dropped',
                within_period_overlap_pairs=int(len(within)), within_period_overlap_max_s=thr,
                within_period_overlap_q99_s=float(within['seconds'].quantile(.99)) if len(within) else None,
                cross_period_overlap_pairs=int((ov['period_a'] != ov['period_b']).sum()),
                duplicates=pairs.to_dict('records'))
    (out / 'checks' / 'cross_period_duplicates.json').write_text(json.dumps(jsonable(xdup), indent=1))
    print('cross-period duplicates:', len(pairs), 'threshold', thr, 's')

    if args.periods == 'stitched':
        used = df[~df['veh'].isin(dropped)]
    else:
        used = df[df['period'] == int(args.periods[1:])]
    start_s, end_s, window = complete_window(used, x_lo, x_hi, args.dt)
    t_ref = P[0]['start_ms'] + 1000 * start_s
    t_end = end_s - start_s
    nt = int(round(t_end / args.dt))
    print('complete window:', json.dumps(jsonable(window)))

    used = used.copy()
    seg, gaps = build_segments(used, t_ref)
    used['x_iso'], _ = isotonic_positions(used)
    seg_iso, _ = build_segments(used, t_ref, x_col='x_iso')
    run = lambda s, mode='signed': grid_fields(s, args.lane, x_lo, args.dx, nx, 0.0, t_end, args.dt, nt, t_end, mode)

    fs, subs = {}, {}
    for mode, s in (('signed', seg), ('clipped', seg), ('monotonic', seg_iso)):
        fs[mode], subs[mode], clipped = run(s, 'clipped' if mode == 'clipped' else 'signed')
        if mode == 'signed':
            clipped_signed = clipped
    neg = negative_displacement_report(seg, clipped_signed)
    mod = np.abs(used['x_iso'] - used['x'])
    per_veh = mod.groupby(used['veh']).max()
    neg['monotonic_position_change'] = dict(rows_changed=int((mod > 0).sum()), mean_abs_m=float(mod.mean()),
                                            max_abs_m=float(mod.max()), vehicles_changed=int((per_veh > 0).sum()),
                                            per_vehicle_max_mean_m=float(per_veh.mean()),
                                            per_vehicle_max_p99_m=float(per_veh.quantile(.99)))
    neg['field_difference_vs_signed'] = {m: {fld: compare(fs[m][fld], fs['signed'][fld]) for fld in ('density', 'speed', 'flow')}
                                        for m in ('clipped', 'monotonic')}
    (out / 'checks' / 'negative_displacement.json').write_text(json.dumps(jsonable(neg), indent=1))
    print('negative displacement:', json.dumps(jsonable({k: neg[k] for k in ('all_lanes', 'lane2_domain', 'monotonic_position_change')})))
    plot_displacement(fs, out / 'figs' / 'displacement_modes.png')

    per_period_cols = {}
    for p in sorted(used['period'].unique()):
        fp, _, _ = run(seg[seg['period'] == p])
        rows = fp['time_spent'].sum(1) > 0
        per_period_cols[f'P{p}'] = dict(rows=int(rows.sum()), mean_vehicles=fp['vehicle_count'][rows].mean(0).round(2).tolist())

    overlaps = {}
    if args.periods == 'stitched':
        seg_all, _ = build_segments(df, t_ref)
        for k in range(1, len(P)):
            res = handover_check(df, dropped, k, P, (x_lo, (x_lo + x_hi) / 2, x_hi - 1e-6), args.lane, x_lo, x_hi)
            res['overlap_comparison'] = overlap_comparison(df, seg_all, dup, k, args.lane, x_lo, args.dx, nx, t_ref)
            overlaps[f'P{k}P{k + 1}'] = res
            (out / 'checks' / f'overlap_P{k}P{k + 1}.json').write_text(json.dumps(jsonable(res), indent=1))
            plot_overlap(res, k, out / 'figs' / f'overlap_P{k}P{k + 1}.png')
            print(f'hand-off P{k}/P{k + 1}:', json.dumps(jsonable({kk: res[kk] for kk in ('duplicates_removed', 'lane_vehicle_count')})))
        del seg_all

    f = fs[args.displacement]
    plot_fields(f, args.dt, args.dx, x_lo, out / 'figs' / 'time_space.png',
                f'NGSIM {args.location} lane {args.lane}, Edie, {args.dx:g} m x {args.dt:g} s ({args.displacement})')
    plot_fd(f, out / 'figs' / 'fundamental_diagram.png')
    if args.check_only:
        print('check-only: wrote', out / 'checks', 'and', out / 'figs')
        return

    sub = subs[args.displacement]
    clipped = clip_segments(seg_iso if args.displacement == 'monotonic' else seg, args.lane, x_lo, x_hi, 0.0, t_end)
    gclip = clip_segments(gaps, args.lane, x_lo, x_hi, 0.0, t_end) if len(gaps) else gaps
    missing_time = np.zeros((nt, nx))
    if len(gclip):
        gsub = edie_integrate(gclip, args.dt, nt, x_lo, args.dx, nx)
        np.add.at(missing_time, (gsub['i'], gsub['j']), gsub['dT'])
    missing = missing_time > 0
    T, D = f['time_spent'], f['distance']
    valid = T > 0
    seg_disp = (clipped['xb'] - clipped['xa']).to_numpy()
    if args.displacement == 'clipped':
        seg_disp = np.maximum(seg_disp, 0)
    assert np.allclose(f['flow'][valid], 3.6 * f['density'][valid] * f['speed'][valid], rtol=1e-8, atol=1e-8)
    t_rel = abs(T.sum() - (clipped['tb'] - clipped['ta']).sum()) / T.sum()
    d_rel = abs(D.sum() - seg_disp.sum()) / abs(D.sum())
    assert t_rel < 1e-10 and d_rel < 1e-10, (t_rel, d_rel)
    vT, vS = np.zeros((nt, nx)), np.zeros((nt, nx))
    np.add.at(vT, (sub['i'], sub['j']), sub['dT'])
    np.add.at(vS, (sub['i'], sub['j']), sub['dT'] * sub['vvel'])
    vvel_cell = np.where(valid, vS / np.where(valid, vT, 1), np.nan)
    checks = dict(edie_identity_max_abs_err=float(np.abs(f['flow'][valid] - 3.6 * f['density'][valid] * f['speed'][valid]).max()),
                  time_conservation_rel_err=float(t_rel), distance_conservation_rel_err=float(d_rel),
                  edie_vs_vvel_speed_mae=float(np.nanmean(np.abs(vvel_cell - f['speed']))),
                  edie_vs_vvel_speed_bias=float(np.nanmean(vvel_cell - f['speed'])),
                  corr_density_speed=float(np.corrcoef(f['density'][valid], f['speed'][valid])[0, 1]),
                  min_density=float(f['density'].min()), max_density=float(f['density'].max()),
                  max_flow=float(f['flow'].max()), min_speed=float(np.nanmin(f['speed'])), max_speed=float(np.nanmax(f['speed'])))

    np.save(out / 'full_speed.npy', f['speed'])
    np.save(out / 'full_density.npy', f['density'])
    np.save(out / 'full_flow.npy', f['flow'])
    np.save(out / 'time_spent.npy', T)
    np.save(out / 'distance.npy', D)
    np.save(out / 'vehicle_count.npy', f['vehicle_count'])
    np.save(out / 'missing_data_mask.npy', missing)
    np.save(out / 'time_s.npy', args.dt * np.arange(nt))
    np.save(out / 'space_m.npy', x_lo + args.dx * np.arange(nx))
    sub.drop(columns=['vvel']).to_csv(out / 'segments.csv.gz', index=False, compression='gzip', float_format='%.6f')

    seeds = [int(s) for s in args.seeds.split(',')]
    obs = sample_probes(sub, f, seeds, nt, nx, out)
    with np.errstate(invalid='ignore', divide='ignore'):
        miss_frac = missing_time[missing] / (missing_time[missing] + T[missing])
    t_abs = (t_ref, t_ref + 1000 * t_end)
    period_meta = [dict(p, used_window_ms=[max(p['start_ms'], t_abs[0]), min(p['end_ms'], t_abs[1])]) for p in P
                   if args.periods == 'stitched' or p['period'] == args.periods]
    meta = dict(
        source=dict(file=Path(args.raw).name, md5=file_md5(args.raw)), location=args.location, lane=args.lane,
        periods=period_meta, period_mode=args.periods,
        stitching=('union of the three periods: each period holds the vehicles that entered during it and tracks them '
                   'to the end of the section, so the overlaps hold complementary vehicles; the few vehicles recorded '
                   'in both periods are removed (cross_period_duplicates)') if args.periods == 'stitched' else 'single period',
        exact_duplicate_rows_removed=dup['exact_duplicate_rows_removed'], duplicate_key_rows=dup['duplicate_key_rows'],
        conflicting_duplicate_rows=dup['conflicting_duplicate_rows'], conflict_rule=None,
        nonconsecutive_frame_count=dup['nonconsecutive_frame_count'], vehicles_with_gaps=dup['vehicles_with_gaps'],
        cross_period_duplicates={k: v for k, v in xdup.items() if k != 'duplicates'} | dict(
            removed=int(len(pairs)), removed_vehicles=sorted(int(v) for v in dropped)),
        overlap_check=overlaps, detection_zone=zone, complete_window=window,
        space_columns_by_period=per_period_cols,
        displacement_mode=args.displacement, negative_displacement=neg,
        lane_change_rule='lane switch at the temporal midpoint of the two samples',
        start_global_time_ms=t_ref, duration_s=float(t_end), dropped_last_row=False,
        x_start_m=x_lo, x_end_m=x_hi, dx_m=args.dx, dt_s=args.dt,
        last_row_duration_s=float(t_end - args.dt * (nt - 1)), shape=[nt, nx],
        axes=['time', 'space along travel direction (Local_Y increases downstream)'],
        position='vehicle front (Local_Y, ft x 0.3048)',
        integration='exact segment clipping of piecewise-linear trajectories at grid boundaries',
        time_s='start of each time row, seconds after start_global_time_ms', space_m='start of each space cell, m (Local_Y)',
        definitions=dict(density='Edie: total time spent / (dx * dt), veh/km',
                         flow='Edie: total distance travelled / (dx * dt), veh/h',
                         speed='Edie: flow / density = distance / time, m/s'),
        vehicles=int(sub['veh'].nunique()), empty_cells=int((T == 0).sum()), missing_data_cells=int(missing.sum()),
        missing_time_fraction=dict(mean=float(miss_frac.mean()) if missing.any() else 0.0,
                                   max=float(miss_frac.max()) if missing.any() else 0.0,
                                   total=float(missing_time.sum() / (missing_time.sum() + T.sum()))),
        vehicles_per_cell=dict(mean=float(f['vehicle_count'].mean()), median=float(np.median(f['vehicle_count'])),
                               min=int(f['vehicle_count'].min())),
        checks=checks, seeds=seeds, nested_rates=list(RATES), observations=obs,
        stats=dict(speed_mean=float(np.nanmean(f['speed'])), density_mean=float(f['density'].mean()),
                   flow_mean=float(f['flow'].mean())))
    (out / 'meta.json').write_text(json.dumps(jsonable(meta), indent=1))
    print(json.dumps(jsonable({k: meta[k] for k in ('shape', 'x_start_m', 'x_end_m', 'duration_s', 'vehicles', 'empty_cells',
                                                    'missing_data_cells', 'vehicles_per_cell', 'checks', 'stats')}), indent=1))
    print(json.dumps({k: v['probe_vehicles'] for k, v in obs.items() if '_s' not in k}))


if __name__ == '__main__':
    main()
