import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ngsim_edie as ne

ORIGINS = (1_000_000, 2_000_000, 3_000_000)


def rows(period, vid, frames, ys, lanes=2, **extra):
    frames = np.asarray(frames)
    n = len(frames)
    d = dict(Vehicle_ID=vid, Frame_ID=frames, Global_Time=ORIGINS[period - 1] + 100 * frames,
             Lane_ID=np.broadcast_to(lanes, n), Local_X=0.0, Local_Y=np.asarray(ys, float), v_Vel=10.0, v_Acc=0.0,
             v_length=15.0, Space_Headway=50.0)
    d.update(extra)
    df = pd.DataFrame(d)
    df['row_hash'] = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return df


def three_periods(*vehicles):
    base = [rows(p, 999, [10, 11], [5000, 5001]) for p in (1, 2, 3)]
    return pd.concat(base + list(vehicles), ignore_index=True)


def segs(t0, x0, t1, x1, lane0=2, lane1=2, veh=1):
    n = len(np.atleast_1d(t0))
    b = lambda v: np.broadcast_to(np.asarray(v, float), n).copy()
    return pd.DataFrame(dict(veh=np.broadcast_to(veh, n), period=1, Vehicle_ID=1, frame0=0, frame1=1,
                             t0=b(t0), t1=b(t1), x0=b(x0), x1=b(x1), lane0=np.broadcast_to(lane0, n),
                             lane1=np.broadcast_to(lane1, n), vvel0=1.0, vvel1=1.0))


def integrate(s, dt=10., nt=3, x0=0., dx=20., nx=3, t_lo=0., t_hi=30.):
    c = ne.clip_segments(s, 2, x0, x0 + dx * nx, t_lo, t_hi)
    return c, ne.edie_integrate(c, dt, nt, x0, dx, nx)


class Intersections(unittest.TestCase):
    def cell(self, sub, i, j, col):
        return sub.loc[(sub['i'] == i) & (sub['j'] == j), col].sum()

    def test_crosses_space_boundary(self):
        _, sub = integrate(segs(1, 10, 6, 30))
        self.assertAlmostEqual(self.cell(sub, 0, 0, 'dT'), 2.5)
        self.assertAlmostEqual(self.cell(sub, 0, 1, 'dT'), 2.5)
        self.assertAlmostEqual(self.cell(sub, 0, 0, 'dD'), 10)
        self.assertAlmostEqual(self.cell(sub, 0, 1, 'dD'), 10)

    def test_crosses_time_boundary(self):
        _, sub = integrate(segs(8, 0, 12, 8))
        self.assertAlmostEqual(self.cell(sub, 0, 0, 'dT'), 2)
        self.assertAlmostEqual(self.cell(sub, 1, 0, 'dT'), 2)
        self.assertAlmostEqual(self.cell(sub, 0, 0, 'dD'), 4)

    def test_crosses_both(self):
        _, sub = integrate(segs(8, 18, 12, 22))
        self.assertAlmostEqual(self.cell(sub, 0, 0, 'dT'), 2)
        self.assertAlmostEqual(self.cell(sub, 1, 1, 'dT'), 2)
        self.assertEqual(len(sub), 2)

    def test_stopped_vehicle(self):
        _, sub = integrate(segs(5, 25, 15, 25))
        self.assertAlmostEqual(self.cell(sub, 0, 1, 'dT'), 5)
        self.assertAlmostEqual(self.cell(sub, 1, 1, 'dT'), 5)
        self.assertEqual(sub['dD'].abs().sum(), 0)

    def test_backward_signed_and_clipped(self):
        s = segs(1, 22, 2, 18)
        c, sub = integrate(s)
        self.assertAlmostEqual(sub['dD'].sum(), -4)
        clipped = ne.edie_integrate(c, 10., 3, 0., 20., 3, displacement='clipped')
        self.assertEqual(clipped['dD'].sum(), 0)
        self.assertAlmostEqual(clipped['dT'].sum(), 1)

    def test_many_cells_conserve(self):
        rng = np.random.default_rng(0)
        t0 = rng.uniform(0, 25, 200)
        x0 = rng.uniform(0, 55, 200)
        s = segs(t0, x0, t0 + rng.uniform(.05, 9, 200), x0 + rng.uniform(-5, 40, 200))
        c, sub = integrate(s)
        self.assertAlmostEqual(sub['dT'].sum(), (c['tb'] - c['ta']).sum(), places=9)
        self.assertAlmostEqual(sub['dD'].sum(), (c['xb'] - c['xa']).sum(), places=9)
        f = ne.fields(sub, 3, 3, np.full((3, 1), 200.))
        ok = f['time_spent'] > 0
        np.testing.assert_allclose(f['flow'][ok], 3.6 * f['density'][ok] * f['speed'][ok], rtol=1e-10)


class Clipping(unittest.TestCase):
    def test_lane_change_midpoint(self):
        c, _ = integrate(segs([1, 1, 1], 0, [2, 2, 2], 10, lane0=[2, 3, 3], lane1=[3, 2, 3]))
        self.assertEqual(len(c), 2)
        self.assertAlmostEqual(c['ta'][0], 1); self.assertAlmostEqual(c['tb'][0], 1.5)
        self.assertAlmostEqual(c['ta'][1], 1.5); self.assertAlmostEqual(c['tb'][1], 2)
        self.assertAlmostEqual(c['xb'][0], 5)

    def test_space_and_time_range(self):
        c, _ = integrate(segs(1, -10, 3, 10), x0=0)
        self.assertAlmostEqual(c['ta'][0], 2); self.assertAlmostEqual(c['xa'][0], 0)
        c, _ = integrate(segs(1, 50, 3, 70))
        self.assertAlmostEqual(c['tb'][0], 2)
        c, _ = integrate(segs(28, 0, 32, 4))
        self.assertAlmostEqual(c['tb'][0], 30)
        c, _ = integrate(segs(1, 70, 2, 70))
        self.assertEqual(len(c), 0)

    def test_period_switch(self):
        s = pd.concat([segs(4, 0, 6, 2), segs(4, 0, 6, 2)], ignore_index=True)
        c = ne.clip_segments(s, 2, 0, 60, np.array([0., 5.]), np.array([5., 30.]))
        self.assertAlmostEqual(c['tb'][0], 5)
        self.assertAlmostEqual(c['ta'][1], 5)


class Preprocessing(unittest.TestCase):
    def test_exact_duplicates_removed_and_gap_not_joined(self):
        a = rows(1, 1, [1, 2, 3, 6, 7], [0, 10, 20, 50, 60])
        df = three_periods(a, a.iloc[:2])
        clean, rep, conf = ne.split_periods_and_dedup(df)
        self.assertEqual(rep['exact_duplicate_rows_removed'], 2)
        self.assertEqual(rep['conflicting_duplicate_rows'], 0)
        self.assertEqual(rep['nonconsecutive_frame_count'], 1)
        clean['x'] = clean['Local_Y'] * ne.FT
        seg, gaps = ne.build_segments(clean, ORIGINS[0])
        mine = seg[seg['Vehicle_ID'] == 1]
        self.assertEqual(list(zip(mine['frame0'], mine['frame1'])), [(1, 2), (2, 3), (6, 7)])
        self.assertEqual(list(zip(gaps['frame0'], gaps['frame1'])), [(3, 6)])

    def test_conflict_detected(self):
        a = rows(1, 1, [1, 2], [0, 10])
        b = rows(1, 1, [2], [11])
        clean, rep, conf = ne.split_periods_and_dedup(three_periods(a, b))
        self.assertEqual(rep['conflicting_duplicate_rows'], 2)
        self.assertEqual(len(conf), 2)

    def test_same_ids_in_two_periods_are_two_vehicles(self):
        clean, rep, _ = ne.split_periods_and_dedup(three_periods(rows(1, 1, [1, 2], [0, 10]), rows(2, 1, [1, 2], [0, 10])))
        self.assertEqual(rep['exact_duplicate_rows_removed'], 0)
        self.assertEqual(clean.loc[clean['Vehicle_ID'] == 1, 'veh'].nunique(), 2)

    def test_lane_reentry_not_joined(self):
        clean, _, _ = ne.split_periods_and_dedup(three_periods(rows(1, 1, [1, 2, 3, 4], [0, 10, 20, 30], lanes=[2, 3, 3, 2])))
        clean['x'] = clean['Local_Y'] * ne.FT
        seg, _ = ne.build_segments(clean, ORIGINS[0])
        c = ne.clip_segments(seg[seg['Vehicle_ID'] == 1], 2, 0, 100, 0, 100)
        self.assertAlmostEqual((c['tb'] - c['ta']).sum(), 0.1)

    def test_isotonic(self):
        clean, _, _ = ne.split_periods_and_dedup(three_periods(rows(1, 1, [1, 2, 3, 4], [0, 10, 8, 20])))
        clean['x'] = clean['Local_Y']
        iso, _ = ne.isotonic_positions(clean)
        mine = iso[clean['Vehicle_ID'].to_numpy() == 1]
        np.testing.assert_allclose(mine, [0, 9, 9, 20])


class Stitching(unittest.TestCase):
    def test_match_duplicates_threshold_and_one_to_one(self):
        ov = pd.DataFrame(dict(veh_a=[100001, 100002, 100003, 100003, 100004], veh_b=[100009, 200001, 200001, 200002, 200003],
                               period_a=[1, 1, 1, 1, 1], period_b=[1, 2, 2, 2, 2], seconds=[5.0, 30.0, 20.0, 4.0, 12.0]))
        pairs, thr, _ = ne.match_duplicates(ov)
        self.assertEqual(thr, 5.0)
        self.assertEqual(sorted(zip(pairs['veh_a'], pairs['veh_b'])), [(100002, 200001), (100004, 200003)])

    def test_body_overlap_finds_copy_not_follower(self):
        f = np.arange(0, 100)
        copy_ = rows(2, 1, f, 100 + 3 * f + 3)
        follower = rows(1, 2, f, 100 + 3 * f - 40)
        df = pd.concat([rows(1, 1, f, 100 + 3 * f), copy_, follower], ignore_index=True)
        df['Global_Time'] = 1_000_000 + 100 * np.tile(f, 3)
        df['period'] = np.repeat([1, 2, 1], 100)
        df['veh'] = df['period'] * ne.VEH_BASE + df['Vehicle_ID']
        df['x'] = df['Local_Y'] * ne.FT
        ov = ne.body_overlaps(df)
        self.assertEqual(list(zip(ov['veh_a'], ov['veh_b'])), [(100001, 200001)])
        self.assertAlmostEqual(ov['seconds'][0], 10.0)

    def test_complete_window(self):
        a = pd.DataFrame(dict(veh=100001, period=1, Lane_ID=2, t=[0., 1.1, 10.9, 12.], x=[-1., 1., 99., 101.]))
        b = pd.DataFrame(dict(veh=100002, period=1, Lane_ID=2, t=[94.9, 95.1], x=[-1., 1.]))
        start, end, info = ne.complete_window(pd.concat([a, b], ignore_index=True), 0., 100., 10., lanes=(2,))
        self.assertEqual((start, end), (20.0, 90.0))


class Probes(unittest.TestCase):
    def test_nested(self):
        rng = np.random.default_rng(0)
        n = 400
        sub = pd.DataFrame(dict(veh=rng.integers(0, 300, n), i=rng.integers(0, 5, n), j=rng.integers(0, 4, n),
                                dT=1.0, dD=5.0))
        f = ne.fields(sub, 5, 4, np.full((5, 1), 200.))
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'observations').mkdir()
            ne.sample_probes(sub, f, [0, 1], 5, 4, Path(d))
            for seed in ('', '_s1'):
                prev = set()
                for rate in ne.RATES:
                    ids = set(np.load(Path(d) / 'observations' / f'probe_ids_{rate:02d}pct{seed}.npy').tolist())
                    self.assertTrue(prev <= ids)
                    prev = ids


if __name__ == '__main__':
    unittest.main()
