import math
import torch
from torch import nn
from torch.nn.functional import logsigmoid


class JointPEGP(nn.Module):
    def __init__(self, method, sites, observations, dt, dx, pressure_scale):
        super().__init__()
        if method not in ('arz', 'lwr') or min(dt, dx) <= 0:
            raise ValueError("Invalid operator or nonpositive coordinate/pressure scale")
        if method == 'arz' and (pressure_scale is None or not math.isfinite(pressure_scale) or pressure_scale <= 0):
            raise ValueError("ARZ requires a finite, positive pressure scale")
        rho, speed = observations.T
        self.method = method
        self.pressure_scale = pressure_scale
        self.dt_dx = dt / dx
        reference = observations.mean(0)
        self.register_buffer('reference', reference)
        slope = ((rho-rho.mean()) * (speed-speed.mean())).sum() / (rho-rho.mean()).square().sum()
        self.register_buffer('slope', slope)
        targets = self.targets(observations)
        self.register_buffer('center', targets.mean(0))
        self.register_buffer('scale', targets.std(0, unbiased=False))
        if not torch.isfinite(slope) or self.scale.min() <= 0:
            raise ValueError('Training requires variation in both observed fields')
        self.sites = nn.Parameter(sites.clone())
        def parameter(value):
            return nn.Parameter(sites.new_tensor(value))
        self.log_lengths = parameter([2., 2.])
        self.log_total_variance = parameter(0.)
        self.physics_logit = parameter(0.)
        count = 1 if method == 'arz' else 2
        self.log_residual_lengths = parameter([[1., 1.]] * count)
        if method == 'lwr':
            self.residual_split_logit = parameter(0.)
        self.log_noise_var = parameter([-3., -3.])
        if method == 'arz':
            self.alpha_logit = parameter(0.)
            self.log_tau = parameter(math.log(10.))
        else:
            self.log_wave = parameter([math.log(max(float(speed.mean()), .1)), math.log(5.)])
            self.weight_logit = parameter(0.)
        n = 2 * len(sites)
        self.q_mean = parameter([0.] * n)
        self.q_raw = nn.Parameter(sites.new_zeros(n, n))

    def targets(self, obs):
        rho, speed = obs.T
        if self.method == 'arz':
            return torch.stack((speed + self.pressure_scale * rho.square()/2, speed), -1)
        return obs

    def _operator_factor(self, dt, dx, i, j, inv):
        def advection(c):
            return inv[0] + c.square()*inv[1] - (dt+c*dx).square()
        if self.method == 'arz':
            rho, v = self.reference
            wave = torch.stack((v, v-rho.square()*self.pressure_scale))*self.dt_dx
            alpha = -self.alpha_logit.sigmoid()
            a, b = alpha/self.log_tau.exp(), (1+alpha)/self.log_tau.exp()
            cross = a*(dt+wave[0]*dx) + b*(dt+wave[1]*dx)
            return a.square() + b.square() + torch.where(
                i == j, advection(wave[i]), torch.where(i == 0, cross, -cross))
        cf, cb = self.log_wave.exp()*self.dt_dx
        weight = self.weight_logit.sigmoid()
        coupling = torch.stack((self.slope.new_ones(()), self.slope))
        return (weight*advection(cf) + (1-weight)*advection(-cb))*coupling[i]*coupling[j]

    @property
    def log_amplitude(self):
        tasks = torch.arange(2, device=self.scale.device)
        inv = (-2*self.log_lengths).exp()
        unit_diagonal = self._operator_factor(0., 0., tasks, tasks, inv) / self.scale.square()
        log_budget = self.log_total_variance + logsigmoid(self.physics_logit)
        return .5 * (log_budget - unit_diagonal.mean().log())

    @property
    def log_residual_sd(self):
        log_budget = self.log_total_variance + logsigmoid(-self.physics_logit)
        if self.method == 'arz':
            return (.5 * (log_budget - self.scale.reciprocal().square().mean().log())).reshape(1)
        log_split = torch.stack((logsigmoid(self.residual_split_logit), logsigmoid(-self.residual_split_logit)))
        return self.scale.log() + .5 * (math.log(2) + log_budget + log_split)

    def kernel(self, x, i, y, j, paired=False):
        if not paired:
            x, i = x[:, None, :], i[:, None]
        delta = x - y
        inv = (-2*self.log_lengths).exp()
        k = (2*self.log_amplitude - .5*(delta.square()*inv).sum(-1)).exp()
        dt, dx = (delta * inv).unbind(-1)
        structure = k * self._operator_factor(dt, dx, i, j, inv)
        resid_index = torch.zeros_like(i) if self.method == 'arz' else i
        residual = (i == j) * (2*self.log_residual_sd[resid_index] -
            .5*(delta.square()*(-2*self.log_residual_lengths[resid_index]).exp()).sum(-1)).exp()
        scale = self.scale[i]*self.scale[j]
        return structure/scale, residual/scale

    @torch.no_grad()
    def kernel_scales(self):
        tasks = torch.arange(2, device=self.sites.device)
        points = self.sites[:1].expand(2, 2)
        physics, residual = self.kernel(points, tasks, points, tasks, paired=True)
        fraction = float(self.physics_logit.sigmoid())
        return dict(total_mean_standardized_variance=float((physics + residual).mean()),
                    physics_fraction=fraction, residual_fraction=1 - fraction,
                    physics_variance_by_target=physics.tolist(), residual_variance_by_target=residual.tolist())

    def inducing(self):
        z = self.sites.repeat_interleave(2, 0)
        ids = torch.arange(2, device=z.device).repeat(len(self.sites))
        K = sum(self.kernel(z, ids, z, ids))
        L = torch.linalg.cholesky(K + torch.eye(len(z),device=z.device,dtype=z.dtype)*1e-6)
        return z, ids, L

    def moments(self, x, inducing):
        z, ids, L = inducing
        xx = x.repeat_interleave(2, 0)
        tasks = ids[:2].repeat(len(x))
        kp, kr = self.kernel(z, ids, xx, tasks)
        A = torch.linalg.solve_triangular(L, kp+kr, upper=False)
        qL = self.q_raw.tril(-1) + self.q_raw.diag().exp().diag()
        def block_gram(features):
            f = features.T.reshape(len(x),2,-1)
            return f @ f.transpose(-1,-2)
        prior = sum(self.kernel(xx.repeat_interleave(2,0), tasks.repeat_interleave(2),
                                x.repeat_interleave(4,0), tasks.repeat(2), paired=True)).reshape(-1,2,2)
        cov = prior - block_gram(A) + block_gram(qL.T @ A)
        weights = torch.linalg.solve_triangular(L.T,self.q_mean[:,None],upper=True)
        parts = [(k.T @ weights).reshape(-1,2) for k in (kp, kr)]
        return sum(parts), cov, parts

    @torch.no_grad()
    def fit_variational_posterior(self, x, y, batch):
        z, ids, L = self.inducing()
        precision = torch.eye(len(ids), dtype=z.dtype, device=z.device)
        rhs = torch.zeros_like(self.q_mean)
        inv_sd = (-.5 * self.log_noise_var).exp()
        for coords, obs in zip(x.split(batch), y.split(batch)):
            tasks = ids[:2].repeat(len(coords))
            cross = sum(self.kernel(z, ids, coords.repeat_interleave(2, 0), tasks))
            features = torch.linalg.solve_triangular(L, cross, upper=False)
            features = features * inv_sd.repeat(len(coords))
            targets = (self.targets(obs) - self.center) / self.scale * inv_sd
            precision.addmm_(features, features.T)
            rhs.addmv_(features, targets.flatten())
        factor = torch.linalg.cholesky(precision)
        self.q_mean.copy_(torch.cholesky_solve(rhs[:, None], factor).flatten())
        q_chol = torch.linalg.cholesky(torch.cholesky_inverse(factor))
        self.q_raw.copy_(q_chol.tril(-1) + q_chol.diag().log().diag())

    def objective(self,x,y,n):
        mean,cov,_ = self.moments(x,self.inducing())
        noise = self.log_noise_var.exp()
        errors = ((self.targets(y)-self.center)/self.scale-mean).square()
        nll = .5*((errors+cov.diagonal(dim1=-2,dim2=-1))/noise + self.log_noise_var + math.log(2*math.pi)).sum(-1).mean()
        diag = self.q_raw.diag()
        kl = .5*(self.q_mean.square().sum()+self.q_raw.tril(-1).square().sum()+
                 (torch.expm1(2*diag)-2*diag).sum())
        return nll + kl/n

    def physical(self, mean, cov):
        values = mean*self.scale + self.center
        latent = cov*self.scale[:,None]*self.scale
        noisy = latent + (self.log_noise_var.exp()*self.scale.square()).diag()
        if self.method == 'lwr':
            return values, latent, noisy
        w1,v = values.T
        pressure = w1 - v
        rho = (2*pressure.clamp_min(0)/self.pressure_scale).sqrt()
        slope = self.pressure_scale*rho
        inv = torch.where(slope>0,1/slope,torch.nan)
        def push(matrix):
            result = matrix.clone()
            result[:,0,0] = inv.square()*(matrix[:,0,0]+matrix[:,1,1]-2*matrix[:,0,1])
            result[:,1,0] = result[:,0,1] = inv*(matrix[:,0,1]-matrix[:,1,1])
            return result
        return torch.stack((rho,v),-1),push(latent),push(noisy)
