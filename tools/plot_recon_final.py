import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from revision_cases import load_case, score

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / 'runs'


def files(ds):
    sweep, base = RUNS / f'sweep_{ds}', RUNS / 'baselines' / ds
    gprot = 'gprot_conv' if ds.startswith('mitra') else 'gprot'
    return [('PEGP–LWR', sweep / 'pegp_final', 'pegp_lwr_{c}'), ('PEGP–ARZ', sweep / 'pegp_final', 'pegp_arz_{c}'),
            ('GP-Rotated', base, gprot + '_{c}'),
            ('PINN–LWR', base, 'pinn_lwr_conv_{c}'), ('PINN–ARZ', base, 'pinn_arz_conv_{c}'),
            ('PRGP–LWR', base, 'prgp_lwr_conv_{c}'), ('PRGP–ARZ', base, 'prgp_arz_conv_{c}'),
            ('TrafficFlowGAN', base, 'tfgan_{c}'), ('ASM', sweep / 'asm', 'asm_{c}')]


ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True)
ap.add_argument('--case', default='10')
ap.add_argument('--out')
a = ap.parse_args()

coords, truth, obs, heldout, dt, dx = load_case(a.dataset, a.case)
preds = []
for name, folder, stem in files(a.dataset):
    stem = stem.format(c=a.case)
    with np.load(folder / f'{stem}.npz') as z:
        p = z['prediction']
    s = score(truth, p, heldout)
    ref = json.loads((folder / f'{stem}.json').read_text())['scores']
    for f in ('speed', 'density'):
        if abs(s[f]['mae'] - ref[f]['mae']) > 1e-6 * max(1, ref[f]['mae']):
            raise ValueError(f'{name} {f}: recomputed MAE {s[f]["mae"]} != stored {ref[f]["mae"]}')
    print(f'{name:15s} speed MAE {s["speed"]["mae"]:.3f}  density MAE {s["density"]["mae"]:.3f}')
    preds.append((name, p, s))

T, X = truth.shape[:2]
extent = [0, T * dt / 60, 0, X * dx]
INK, MUTED = '#1f2328', '#59636e'
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 8, 'axes.titlesize': 9, 'axes.titlecolor': INK, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#8c959f'})
ncol = 5
fig, axes = plt.subplots(4, ncol, figsize=(15, 10.5), constrained_layout=True)
best = {f: min(s[f]['mae'] for _, _, s in preds) for f in ('speed', 'density')}
for r, (k, f, unit, label, cmap) in enumerate([(1, 'speed', 'm/s', 'Speed (m/s)', 'viridis'),
                                               (0, 'density', 'veh/km', 'Density (veh/km)', 'magma_r')]):
    vmax = np.nanpercentile(truth[..., k], 99.5)
    cm = plt.get_cmap(cmap).with_extremes(bad='#d9d9d9')
    panels = [('Ground truth', truth[..., k], False)] + \
             [(f'{n}, MAE {s[f]["mae"]:.3f} {unit}', p[..., k], s[f]['mae'] == best[f]) for n, p, s in preds]
    for i, (title, data, isbest) in enumerate(panels):
        ax = axes[2 * r + i // ncol, i % ncol]
        im = ax.imshow(data.T, origin='lower', aspect='auto', extent=extent, interpolation='nearest',
                       cmap=cm, vmin=0, vmax=vmax)
        ax.set_title(title, loc='left', fontweight='bold' if isbest else 'normal')
        ax.set_xlabel('Time (min)')
        ax.set_ylabel('Position (m)')
        fig.colorbar(im, ax=ax, pad=.02, fraction=.06).set_label(label)
out = Path(a.out) if a.out else ROOT / 'results' / 'figures' / f'recon_{a.dataset.split("_20m")[0]}_{a.case}.png'
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=300)
fig.savefig(out.with_suffix('.pdf'))
print(out)
