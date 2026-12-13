import argparse
import json
from pathlib import Path

import numpy as np
import torch

from revision_cases import load_case, score
from revision_pegp import JointPEGP

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'runs/sweep_highd_20m10s/kernel_diagnostics/full_model'
OUT = ROOT / 'results/uq_highd'
FIELDS = ('density', 'speed')


def rebuild(method, rate, seed, dataset):
    stem = MODELS / f'pegp_{method}_rate{rate}_seed{seed}'
    meta = json.loads(stem.with_suffix('.json').read_text())
    saved = torch.load(stem.with_suffix('.pt'), map_location='cpu', weights_only=True)
    case = f'{rate}' if seed == 0 else f'{rate}s{seed}'
    coords, truth, obs, heldout, dt, dx = load_case(dataset, case)
    if (dt, dx) != (saved['dt'], saved['dx']) or saved['method'] != method:
        raise ValueError(f'{stem.name}: saved model does not match the case')
    seen = np.isfinite(obs[..., 0])
    state = saved['state']
    observations = torch.as_tensor(obs[seen], dtype=torch.float64)
    pressure = meta['info']['pressure_scale'] if method == 'arz' else None
    model = JointPEGP(method, state['sites'], observations, dt, dx, pressure)
    model.load_state_dict(state)
    model.eval()
    return model, meta, coords, truth, heldout, dt, dx


def moments_on_grid(model, coords):
    grid = torch.as_tensor(coords.reshape(-1, 2), dtype=torch.float64)
    means, latent, noisy = [], [], []
    with torch.no_grad():
        factors = model.inducing()
        for chunk in grid.split(2048):
            mean, cov, _ = model.moments(chunk, factors)
            m, lat, obs = model.physical(mean, cov)
            means.append(m.numpy())
            latent.append(lat.diagonal(dim1=-2, dim2=-1).numpy())
            noisy.append(obs.diagonal(dim1=-2, dim2=-1).numpy())
    shape = coords.shape[:-1] + (2,)
    mean, lat_var, obs_var = (np.concatenate(v).reshape(shape) for v in (means, latent, noisy))
    return mean, np.sqrt(lat_var), np.sqrt(obs_var)


def summarize(model, mean, lat_sd, obs_sd, truth, heldout):
    out = dict(noise_sd_phys=dict(zip(('target1', 'target2'),
                                      (model.log_noise_var.detach().exp().sqrt() * model.scale).tolist())))
    for k, f in enumerate(FIELDS):
        test = heldout & np.isfinite(truth[..., k])
        ok = test & np.isfinite(obs_sd[..., k])
        err = np.abs(mean[..., k] - truth[..., k])
        out[f] = dict(test_cells=int(test.sum()), test_cells_without_finite_sd=int((test & ~ok).sum()),
                      mean_latent_sd=float(np.nanmean(lat_sd[..., k][ok])),
                      mean_observation_sd=float(np.nanmean(obs_sd[..., k][ok])),
                      latent_sd_range=[float(np.nanmin(lat_sd[..., k])), float(np.nanmax(lat_sd[..., k]))],
                      observation_sd_range=[float(np.nanmin(obs_sd[..., k])), float(np.nanmax(obs_sd[..., k]))],
                      coverage95_observation=float((err[ok] <= 1.959964 * obs_sd[..., k][ok]).mean()))
    return out


def figure(results, rates, dt, dx, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    INK, MUTED, BAD = '#1f2328', '#59636e', '#d9d9d9'
    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'axes.edgecolor': '#8c959f',
                         'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlecolor': INK})
    truth = results[('lwr', rates[0])]['truth']
    lim = {k: (np.nanpercentile(truth[..., k], .5), np.nanpercentile(truth[..., k], 99.5)) for k in (0, 1)}
    T, X = truth.shape[:2]
    extent = [0, T * dt, 0, X * dx]
    fig = plt.figure(figsize=(12.5, 4.35 * len(rates)))
    outer = GridSpec(len(rates), 2, figure=fig, hspace=.32, wspace=.16, left=.05, right=.955, top=.975, bottom=.04)
    unit = {0: 'veh/km', 1: 'm/s'}
    for r, rate in enumerate(rates):
        for c, method in enumerate(('lwr', 'arz')):
            res = results[(method, rate)]
            sd = res['latent_sd'] if method == 'lwr' else res['observation_sd']
            kind = 'latent $\\sigma$' if method == 'lwr' else 'predictive $\\sigma$'
            inner = outer[r, c].subgridspec(2, 2, hspace=.42, wspace=.38)
            for i, (k, name, sym) in enumerate(((1, 'Speed', 'u'), (0, 'Density', '\\rho'))):
                for j in range(2):
                    ax = fig.add_subplot(inner[i, j])
                    if j == 0:
                        data, cmap, (lo, hi) = res['mean'][..., k], 'viridis', lim[k]
                        title = f'{name} mean $\\mu_{{{sym}}}$'
                        label = f'{sym_label(name)} ({unit[k]})'
                    else:
                        data, cmap = sd[..., k], 'magma'
                        lo, hi = np.nanpercentile(data, [1, 99])
                        title = f'{name} uncertainty ({kind})'
                        label = f'$\\sigma_{{{sym}}}$ ({unit[k]})'
                    cm = plt.get_cmap(cmap).with_extremes(bad=BAD)
                    im = ax.imshow(data.T, origin='lower', aspect='auto', extent=extent, interpolation='nearest',
                                   cmap=cm, vmin=lo, vmax=hi)
                    ax.set_title(title, loc='left', pad=3)
                    ax.text(-.02, 1.13, 'ABCD'[2 * i + j], transform=ax.transAxes, fontweight='bold', fontsize=8,
                            ha='right', va='bottom', color=INK)
                    cb = fig.colorbar(im, ax=ax, pad=.03, fraction=.07)
                    cb.ax.tick_params(labelsize=6, colors=MUTED)
                    cb.set_label(label, fontsize=6.5, color=MUTED)
                    if i == 1:
                        ax.set_xlabel('Time (s)')
                    if j == 0:
                        ax.set_ylabel('Space (m)')
            s = res['scores']
            name = 'PEGP--LWR'.replace('--', '–') if method == 'lwr' else 'PEGP–ARZ'
            fig.text(outer[r, c].get_position(fig).x0 + outer[r, c].get_position(fig).width / 2,
                     outer[r, c].get_position(fig).y0 - .028,
                     f'{name} ({rate}% penetration rate)   test MAE: speed {s["speed"]["mae"]:.3f} m/s, '
                     f'density {s["density"]["mae"]:.2f} veh/km', ha='center', va='top', fontsize=8, color=INK)
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'), dpi=200)


def sym_label(name):
    return dict(Speed='$u$', Density='$\\rho$')[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='highd_20m10s')
    ap.add_argument('--rates', default='10,20,40')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rates = [int(r) for r in a.rates.split(',')]
    results, summary = {}, {}
    for method in ('lwr', 'arz'):
        for rate in rates:
            model, meta, coords, truth, heldout, dt, dx = rebuild(method, rate, a.seed, a.dataset)
            mean, lat_sd, obs_sd = moments_on_grid(model, coords)
            s = score(truth, mean, heldout)
            for f in FIELDS:
                for m in ('mae', 'rmse'):
                    if not np.isclose(s[f][m], meta['scores'][f][m], rtol=1e-9, atol=0):
                        raise ValueError(f'{method} {rate}%: {f} {m} {s[f][m]} != saved {meta["scores"][f][m]}')
            tag = f'{method}_rate{rate}_seed{a.seed}'
            np.savez_compressed(out / f'uq_{tag}.npz', mean=mean, latent_sd=lat_sd, observation_sd=obs_sd,
                                heldout=heldout, fields=np.array(FIELDS))
            summary[tag] = dict(scores=s,
                                pressure_scale=model.pressure_scale if method == 'arz' else None,
                                density_clipped_cells=int((mean[..., 0] == 0).sum()) if method == 'arz' else 0,
                                **summarize(model, mean, lat_sd, obs_sd, truth, heldout))
            results[(method, rate)] = dict(mean=mean, latent_sd=lat_sd, observation_sd=obs_sd, truth=truth, scores=s)
            d = summary[tag]
            print(f'{tag:22s} scores match saved refit | speed sd lat {d["speed"]["mean_latent_sd"]:.3f} '
                  f'obs {d["speed"]["mean_observation_sd"]:.3f} cov95 {d["speed"]["coverage95_observation"]:.3f} | '
                  f'density sd lat {d["density"]["mean_latent_sd"]:.2f} obs {d["density"]["mean_observation_sd"]:.2f} '
                  f'cov95 {d["density"]["coverage95_observation"]:.3f}', flush=True)
    (out / 'uq_summary.json').write_text(json.dumps(summary, indent=1))
    figure(results, rates, dt, dx, out / f'PEGP_UQ_highd_rates{"_".join(map(str, rates))}')
    print(out)


if __name__ == '__main__':
    main()
