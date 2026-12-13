from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr


@dataclass
class ARZ:
    c0: float
    c1: float
    kappa: float
    tau: float
    rho0: float
    alpha: float = None
    s_ref: float = 25.0

    def __post_init__(self):
        if self.alpha is None:
            self.alpha = self.c1 / (self.kappa * self.rho0)

    @property
    def v0(self):
        return self.c0 + self.c1 * self.rho0

    @property
    def beta(self):
        return 1 + self.alpha

    @property
    def lambdas(self):
        return self.v0, self.v0 - self.kappa * self.rho0 ** 2

    @property
    def ab(self):
        return self.alpha / self.tau, self.beta / self.tau

    def P(self, rho):
        return self.kappa * rho ** 2 / 2

    def P_inv(self, p):
        return np.where(p >= 0, np.sqrt(2 * np.clip(p, 0, None) / self.kappa), np.nan)

    def w0(self):
        return np.array([self.v0 + self.P(self.rho0), self.v0])

    def to_W(self, rho, v):
        w0 = self.w0()
        return v + self.P(rho) - w0[0], v - w0[1]

    def from_W(self, W1, W2):
        w0 = self.w0()
        w1, w2 = W1 + w0[0], W2 + w0[1]
        return self.P_inv(w1 - w2), w2

    def check(self):
        l1, l2 = self.lambdas
        issues = []
        if not self.c1 < 0: issues.append('c1 >= 0')
        if not self.kappa > 0: issues.append('kappa <= 0')
        if not self.tau > 0: issues.append('tau <= 0')
        if not self.v0 > 0: issues.append('v0 <= 0')
        if not -1 < self.alpha < 0: issues.append('alpha outside (-1, 0)')
        if not l2 < l1: issues.append('lambda2 >= lambda1')
        return issues

    def describe(self):
        l1, l2 = self.lambdas
        a, b = self.ab
        c_eq = self.v0 + self.rho0 * self.c1
        return {**asdict(self), 'v0': self.v0, 'beta': self.beta, 'lambda1': l1, 'lambda2': l2, 'a': a, 'b': b,
                'c_eq': c_eq, 'c_slow': l2, 'rho0_veh_km': 1000 * self.rho0, 'rho_jam_veh_km': -1000 * self.c0 / self.c1,
                'subcharacteristic_c_slow_le_c_eq_le_v0': bool(l2 <= c_eq <= self.v0), 'issues': self.check()}


def _diff_rows(valid, stencil):
    nt, nx = valid.shape
    if stencil == 'central':
        i, j = np.nonzero(valid)
        inner = (i > 0) & (i < nt - 1) & (j > 0) & (j < nx - 1)
        i, j = i[inner], j[inner]
        ok = valid[i - 1, j] & valid[i + 1, j] & valid[i, j - 1] & valid[i, j + 1]
        i, j = i[ok], j[ok]
        Dt = [(i + 1, j, .5), (i - 1, j, -.5)]
        Dx = [(i, j + 1, .5), (i, j - 1, -.5)]
        J = [(i, j, 1.)]
        centres = np.stack([i, j], 1).astype(float)
    elif stencil == 'box':
        i, j = np.nonzero(valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:])
        Dt = [(i + 1, j, .5), (i + 1, j + 1, .5), (i, j, -.5), (i, j + 1, -.5)]
        Dx = [(i, j + 1, .5), (i + 1, j + 1, .5), (i, j, -.5), (i + 1, j, -.5)]
        J = [(i, j, .25), (i, j + 1, .25), (i + 1, j, .25), (i + 1, j + 1, .25)]
        centres = np.stack([i + .5, j + .5], 1)
    else:
        raise ValueError(stencil)
    return centres, Dt, Dx, J


def operator(valid, dt, dx, arz, stencil='central'):
    nt, nx = valid.shape
    index = -np.ones(valid.shape, dtype=np.int64)
    index[valid] = np.arange(valid.sum())
    N = int(valid.sum())
    centres, Dt, Dx, J = _diff_rows(valid, stencil)
    M = len(centres)
    rows = np.arange(M)

    def mat(terms, scale):
        r, c, v = [], [], []
        for ii, jj, coef in terms:
            r.append(rows); c.append(index[ii, jj]); v.append(np.full(M, coef * scale))
        return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(M, N)) if M else sp.csr_matrix((0, N))

    Dt_m, Dx_m, J_m = mat(Dt, 1 / dt), mat(Dx, 1 / dx), mat(J, 1.)
    l1, l2 = arz.lambdas
    a, b = arz.ab
    L = sp.bmat([[Dt_m + l1 * Dx_m - a * J_m, b * J_m], [-a * J_m, Dt_m + l2 * Dx_m + b * J_m]], format='csr')
    used = np.zeros(N, dtype=bool)
    if M:
        used[np.unique(L[:, :N].indices)] = True
    return L, dict(index=index, N=N, M=M, centres=centres, constrained_fraction=float(used.mean()) if N else 0.)


def project(A, y, atol=1e-12, btol=1e-12, maxiter=200000):
    sol = lsmr(A.T.tocsr(), y, atol=atol, btol=btol, maxiter=maxiter)
    mu = sol[0]
    r = A.T @ mu
    z = y - r
    n = np.sqrt(y.size)
    nr, ny, nz = np.linalg.norm(r), np.linalg.norm(y), np.linalg.norm(z)
    Ay = np.linalg.norm(A @ y)
    normA = sp.linalg.norm(A, 'fro')
    cert = abs(r @ y) / nr / n if nr > 0 else 0.
    floor = nr / n
    d = dict(floor=floor, certificate=cert,
             Az_rel_fro=float(np.linalg.norm(A @ z) / (normA * ny + 1e-300)),
             Az_over_Ay=float(np.linalg.norm(A @ z) / (Ay + 1e-300)),
             orthogonality=float(abs(z @ r) / (nz * nr + 1e-300)),
             floor_vs_cert_rel=float(abs(floor - cert) / max(floor, 1e-300)),
             istop=int(sol[1]), itn=int(sol[2]), normr=float(sol[3]), normar=float(sol[4]), norma=float(sol[5]),
             conda=float(sol[6]), y_rms=float(ny / n), Ay_norm=float(Ay))
    d['accepted'] = bool(d['Az_rel_fro'] <= 1e-8 and (d['Az_over_Ay'] <= 1e-6 or Ay < 1e-12)
                         and d['orthogonality'] <= 1e-6 and (d['floor_vs_cert_rel'] <= 1e-6 or floor < 1e-12))
    return z, r, d


def state(rho, v, mask, arz):
    W1, W2 = arz.to_W(rho[mask], v[mask])
    return np.concatenate([W1, W2]) / arz.s_ref


def unstate(y, mask, arz):
    N = int(mask.sum())
    W = np.full((2,) + mask.shape, np.nan)
    W[0][mask], W[1][mask] = arz.s_ref * y[:N], arz.s_ref * y[N:]
    return W
