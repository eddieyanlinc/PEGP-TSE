import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results' / 'mitra_nullspace'


def rows(name):
    return list(csv.DictReader(open(R / name)))


def num(r, k):
    return float(r[k])


def main():
    fixed, sweep, synth = rows('metrics.csv'), rows('parameter_sweep.csv'), rows('synthetic/synthetic_metrics.csv')
    lines = ['| Dataset | Grid | Stencil | Reference | Joint RMSE floor | Lower certificate | floor / state RMS | Speed RMSE (m/s) | Density RMSE (veh/km) | Admissible projection (%) | v >= 0 and admissible (%) |',
             '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    fmt = lambda r, ref, name: (f"| {name} | {r['grid']} | {r['stencil']} | {ref} | {num(r, 'joint_rmse_floor_est'):.4f} | {num(r, 'joint_rmse_lower_certificate'):.4f} | "
                                f"{num(r, 'floor_over_state_rms'):.3f} | {num(r, 'speed_rmse_mps'):.2f} | {num(r, 'density_rmse_veh_km'):.1f} | "
                                f"{num(r, 'projection_admissible_pct'):.1f} | {num(r, 'projection_physical_pct'):.1f} |")
    for kind in ('sampled', 'edie_aggregate'):
        r = [r for r in synth if r['synthetic_type'] == kind and r['grid'] == '20m10s' and r['stencil'] == 'central' and r['mask'] == 'full'][0]
        lines.append(fmt(r, 'fixed', f'Synthetic linear ({kind.replace("_", " ")})'))
    for s in ('T3', 'T4', 'T8'):
        r = [r for r in fixed if r['scenario'] == s and r['lane'] == '4' and r['grid'] == '20m10s' and r['stencil'] == 'central' and r['variant'] == 'signed'][0]
        lines.append(fmt(r, 'fixed (54.9 veh/km)', s))
        b = min([r for r in sweep if r['scenario'] == s], key=lambda r: num(r, 'joint_rmse_floor_est'))
        lines.append(fmt(b, f"best tested ({num(b, 'rho0_veh_km'):.1f} veh/km)", s))
    (R / 'results_table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))



if __name__ == '__main__':
    main()
