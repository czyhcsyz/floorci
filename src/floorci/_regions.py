"""Acceptance regions for one task, stored as tables.

Standardise by the reference scale s~: theta enters as mu = (theta - centre)/s~, the estimate as
t = (theta_hat - theta)/s_hat, which is t-distributed with nu = n - 1 degrees of freedom.  For a candidate mu the
acceptance region in t is a likelihood-ratio region A(mu) = {t : f_nu(t) >= k g_mu(t)} with t_nu-mass gamma(mu),
the target coverage, where
    g_mu(t) = E_rho[rho m(mu + t rho)],  rho^2 ~ chi2_nu / nu,  m = N(0, 1) * t3(variance omega^2),
and omega = tau~/s~.  The reference density m sets where the regions sit, and so the expected widths; it does not
affect coverage.  With unimodal log f_nu - log g_mu, A(mu) = [F^-1(q), F^-1(q + gamma)] where q equalises the
likelihood ratio at both ends.  A table stores r(mu) = q / (1 - gamma) on mu = 0, 0.05, ..., 40 for one omega on a
log grid; r(-mu) = 1 - r(mu).  At use the mass is the exact gamma(mu) of the task's own omega, so coverage is exact
whichever grid point gives the shape.
"""

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import chi2, norm
from scipy.stats import t as tdist

GMAX = 0.9995  # coverage is capped here so that every region is bounded
OMEGA_GRID = np.exp(np.linspace(np.log(0.05), np.log(20.0), 121))
MU = np.round(np.arange(0, 40 + 1e-9, 0.05), 10)


def gamma_curve(mu, omega, f, L, a):
    """Target coverage min{GMAX, max{L, 1 - a + f a (1 - mu^2/omega^2)}}: a parabola in mu truncated at the floor L;
    a = 1 - average, f = slope."""
    return np.clip(1 - a + f * a * (1 - np.asarray(mu) ** 2 / omega**2), L, GMAX)


class ReferenceDensity:
    """m(x) = int phi(x - mu) pi(mu) dmu for pi a t_3 density with variance omega^2, as log m on a grid."""

    def __init__(self, omega, xr=150.0, h=0.01):
        x = np.arange(-xr, xr + h / 2, h)
        pr = 4 * xr + 400.0
        mu = np.arange(-pr, pr + h / 2, h)
        sc = omega / np.sqrt(3.0 / (3.0 - 2))
        p = tdist.pdf(mu / sc, 3.0) / sc
        e = np.arange(-60, 60 + h / 2, h)
        k = norm.pdf(e)
        full = fftconvolve(p, k) * h  # grid starts at mu[0] + e[0]
        x0 = mu[0] + e[0]
        idx = np.round((x - x0) / h).astype(int)
        m = np.maximum(full[idx], 1e-300)
        self.x, self.logm_g = x, np.log(m)

    def logm(self, x):
        return np.interp(x, self.x, self.logm_g)


class RegionTable:
    """Acceptance regions for one grid value omega, nu degrees of freedom and coverage curve (a, f, L)."""

    def __init__(self, omega, nu, f, L, a, nrho=200):
        self.omega, self.f, self.L, self.a_curve = float(omega), f, L, a
        self.nu = int(nu)
        self.dist = tdist(self.nu)
        self.marg = ReferenceDensity(self.omega)
        # Gauss-Legendre nodes in log v, v ~ chi2_nu, accurate in the tails
        lo_, hi_ = np.log(chi2.ppf(1e-13, self.nu)), np.log(chi2.isf(1e-13, self.nu))
        x, w = np.polynomial.legendre.leggauss(nrho)
        s = lo_ + (x + 1) * (hi_ - lo_) / 2
        v = np.exp(s)
        wv = w * (hi_ - lo_) / 2 * chi2.pdf(v, self.nu) * v
        self.rho, self.wrho = np.sqrt(v / self.nu), wv / wv.sum()
        gam = gamma_curve(MU, self.omega, f, L, a)
        lo = np.full(MU.shape, 1e-13)
        hi = 1 - gam - 1e-13
        for _ in range(64):
            q = (lo + hi) / 2
            D = self.ell(MU, self.dist.ppf(q)) - self.ell(MU, self.dist.ppf(q + gam))
            lo = np.where(D < 0, q, lo)
            hi = np.where(D < 0, hi, q)
        q = (lo + hi) / 2
        self.gam, self.q = gam, q
        self.r = q / (1 - gam)
        self.a, self.b = self.dist.ppf(q), self.dist.ppf(q + gam)
        self.R0 = float(max(np.abs(self.a).max(), np.abs(self.b).max()))

    def logg(self, mu, t):
        x = mu[:, None] + t[:, None] * self.rho[None, :]
        return np.log(np.sum((self.wrho * self.rho)[None, :] * np.exp(self.marg.logm(x)), axis=1))

    def ell(self, mu, t):
        """log likelihood ratio l = log f_nu(t) - log g_mu(t)"""
        return self.dist.logpdf(t) - self.logg(mu, t)
