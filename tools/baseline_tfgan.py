import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / 'external' / 'trafficflowgan'))
from src.models.flow_learning_z import RealNVP_lz
from src.layers.physics import GaussianARZ

from revision_cases import load_case, score, station_grid
from baseline_gp import affine_fd

torch.set_default_dtype(torch.float32)

OUT = TOOLS.parent / 'runs' / 'baselines'
CFG = dict(n_transformation=6, s_net=(2, 256), t_net=(2, 256), z_net=(2, 64), lr=1e-3, batch=500, alpha=.5,
           alpha_u_rho=.5, n_repeat=10, mu_tau=27.5, epochs=20000, n_noise=20, noise=.02, phys_frac=.8, samples=100)


class Discriminator(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        nn = torch.nn
        self.body = nn.Sequential(
            nn.Conv2d(2, 4, 3, 2, 2, bias=False), nn.Tanh(),
            nn.Conv2d(4, 8, 3, 2, 2, bias=False), nn.BatchNorm2d(8), nn.Tanh(),
            nn.Conv2d(8, 16, 3, 2, 2, bias=False), nn.BatchNorm2d(16), nn.Tanh(),
            nn.Conv2d(16, 24, 3, 2, 2, bias=False), nn.BatchNorm2d(24), nn.Tanh())
        with torch.no_grad():
            h, w = self.body(torch.zeros(2, 2, *shape)).shape[2:]
        self.head = nn.Conv2d(24, 1, (h, w), 1, 0, bias=False)

    def forward(self, image):
        return self.head(self.body(image)).reshape(-1)


def tfgan(coords, obs, dt, dx, device, seed=0, gan=True, cfg=CFG, log_every=1000):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    seen = np.isfinite(obs[..., 0])
    xt = np.stack([coords[..., 1] * dx, coords[..., 0] * dt], -1).astype(np.float32)
    y = np.stack([obs[..., 0] / 1000, obs[..., 1]], -1)
    x_obs, y_obs = xt[seen], y[seen].astype(np.float32)
    spread = y_obs.std(0)
    reps = np.repeat(np.arange(len(x_obs)), cfg['n_noise'])
    x_train = x_obs[reps]
    y_train = (y_obs[reps] + cfg['noise'] * spread * rng.standard_normal((len(reps), 2))).astype(np.float32)
    stats = np.concatenate([y_train, x_train], 1)
    mean, std = stats.mean(0).astype(np.float32), stats.std(0).astype(np.float32)
    all_x = xt.reshape(-1, 2)
    n_phys = int(cfg['phys_frac'] * len(all_x))
    if station_grid(coords):
        x_phys = rng.uniform(all_x.min(0), all_x.max(0), (n_phys, 2)).astype(np.float32)
    else:
        x_phys = all_x[rng.choice(len(all_x), n_phys, replace=False)]

    v_free, rho_jam = affine_fd(obs[seen])
    s_args = (4, 2, *cfg['s_net']); t_args = (4, 2, *cfg['t_net']); z_args = (2, 2, *cfg['z_net'])
    act = lambda last: dict(activation_type='leaky_relu', last_activation_type=last, device=device)
    model = RealNVP_lz(2, cfg['n_transformation'], 'True', mean, std, device, s_args, t_args, act('tanh'), act('tanh'),
                       z_args, z_args, act('tanh'), act('sigmoid')).to(device)
    meta = dict(mu_rhomax=float(rho_jam / 1000), mu_umax=float(v_free), mu_tau=cfg['mu_tau'],
                sigma_rhomax=0., sigma_umax=0., sigma_tau=0.)
    trainable = {k: str(k.startswith('mu_')) for k in meta}
    physics = GaussianARZ(meta, trainable, {}, {},
                          dict(alpha=cfg['alpha'], n_repeat=cfg['n_repeat'], alpha_u_rho=cfg['alpha_u_rho']),
                          train=False, device=device).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg['lr'])

    shape = obs.shape[:2]
    mask = torch.as_tensor(seen, device=device)
    centre = torch.as_tensor(mean[:2], device=device).view(1, 2, 1, 1)
    scale = torch.as_tensor(std[:2], device=device).view(1, 2, 1, 1)
    real_field = torch.as_tensor(np.nan_to_num(y), dtype=torch.float32, device=device).permute(2, 0, 1)[None]
    grid = torch.as_tensor(all_x, device=device)

    def image(field, noise=0.):
        z = (field - centre) / scale
        if noise:
            z = z + noise * torch.randn_like(z)
        return torch.where(mask, z, torch.zeros_like(z))

    def generate():
        rho, u = model.test(grid)
        return torch.stack([rho.reshape(shape), u.reshape(shape)])[None]

    if gan:
        disc = Discriminator(shape).to(device)
        opt_d = torch.optim.Adam(disc.parameters(), lr=1e-3)
    history = []
    for epoch in range(cfg['epochs']):
        idx = rng.choice(len(x_train), cfg['batch'], replace=False)
        log_p, _ = model.log_prob(y_train[idx], x_train[idx])
        nll = -log_p.mean()
        phys, _, _ = physics.get_residuals(model, x_phys[rng.choice(len(x_phys), cfg['batch'], replace=False)])
        loss = cfg['alpha'] * nll + (1 - cfg['alpha']) * phys.mean()
        if gan:
            real = image(real_field, cfg['noise'])
            if epoch % 3 == 0:
                opt_d.zero_grad()
                fake = image(generate().detach())
                loss_d = -(torch.log(1 - torch.sigmoid(disc(real)) + 1e-8) + torch.log(torch.sigmoid(disc(fake)) + 1e-8)).sum()
                loss_d.backward()
                opt_d.step()
            fake = image(generate())
            mse = ((fake - image(real_field)) ** 2).sum() / (2 * mask.sum())
            loss = loss + disc(fake).sum() + mse * math.exp(-epoch / 1000)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite loss at step {epoch}')
        if (epoch + 1) % log_every == 0:
            history.append([epoch + 1, float(nll), float(phys.mean()), float(loss)])
            print(f'step {epoch + 1} nll {float(nll):.4f} phys {float(phys.mean()):.4f} loss {float(loss):.4f}', flush=True)

    torch.manual_seed(seed + 1)
    with torch.no_grad():
        draws = [torch.cat(model.test(chunk), 1) for _ in range(cfg['samples']) for chunk in [grid]]
    pred = torch.stack(draws).mean(0).cpu().numpy().reshape(*shape, 2)
    pred[..., 0] *= 1000
    info = dict(u_max=float(v_free), rho_max_veh_km=float(rho_jam), tau_param=cfg['mu_tau'], gan=gan,
                history=history, cfg=cfg)
    return pred, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('case')
    ap.add_argument('--no-gan', action='store_true')
    ap.add_argument('--epochs', type=int, default=CFG['epochs'])
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    coords, truth, obs, heldout, dt, dx = load_case(a.dataset, a.case)
    t0 = time.time()
    pred, info = tfgan(coords, obs, dt, dx, device, gan=not a.no_gan, cfg=dict(CFG, epochs=a.epochs))
    method = 'tfgan' + ('' if a.no_gan else '_gan')
    result = dict(dataset=a.dataset, case=a.case, method=method, seconds=time.time() - t0,
                  scores=score(truth, pred, heldout), dt=dt, dx=dx, info=info)
    out = OUT / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'{method}_{a.case}.npz', prediction=pred)
    (out / f'{method}_{a.case}.json').write_text(json.dumps(result, indent=1))
    print('RESULT', json.dumps(result['scores']), flush=True)


if __name__ == '__main__':
    main()
