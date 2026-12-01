"""Test inversion: the interval of a task is the hull of the candidate values whose acceptance region contains its
estimate.  All tasks are handled together, in chunks of similar scan length.
"""

import numpy as np
from scipy.special import stdtr

from ._regions import GMAX, MU, OMEGA_GRID

LOGG = np.log(OMEGA_GRID)
DMU = 0.05
NMU = len(MU)


def omega_index(omega):
    """index of the grid point nearest to each omega, on the log scale"""
    return np.abs(LOGG[None, :] - np.log(np.asarray(omega, float))[:, None]).argmin(1)


def _cdf_pair(t, nu):
    """(F(t), F(-t)) for the t distribution with nu degrees of freedom; each tail computed directly."""
    at = -np.abs(t)
    c = stdtr(nu, at)
    lo = np.where(t <= 0, c, 1 - c)
    up = np.where(t <= 0, 1 - c, c)
    return lo, up


def _r_rows(rows, mu):
    """r(mu) for mu (k, P), each row of mu with its own table row (k, 801); linear in |mu|, flat beyond 40,
    r(-mu) = 1 - r(mu)."""
    a = np.minimum(np.abs(mu) / DMU, NMU - 1.0)
    i = np.minimum(a.astype(np.int64), NMU - 2)
    fr = a - i
    ii = np.arange(rows.shape[0])[:, None]
    r = rows[ii, i] * (1 - fr) + rows[ii, i + 1] * fr
    return np.where(mu >= 0, r, 1 - r)


def _accept(mu, x, rho, om, rows, nu, cv):
    a, f, L = cv
    g = np.clip(1 - a + f * a * (1 - mu**2 / om**2), L, GMAX)
    r = _r_rows(rows, mu)
    Flo, Fup = _cdf_pair((x - mu) / rho, nu)
    return (Flo >= r * (1 - g)) & (Fup >= (1 - r) * (1 - g))


def invert(x, rho, om, curve, nu, table, step=0.01, nbis=40, max_points=1_500_000):
    """Hull of {mu : mu + rho a(mu) <= x <= mu + rho b(mu)} for every task, in standardised units.
    x, rho, om: (K,) arrays (om exact, used in the coverage curve); nu: (K,) ints; curve: (a, f, L);
    table(grid index, nu) -> (r, R0).  The region's shape comes from the grid point nearest to om; its mass is the
    exact gamma(mu; om).  A scan on a grid of step `step` finds the accepted points; each end is then refined by
    bisection.  Returns lo, hi (nan when the set is empty)."""
    x, rho, om = (np.asarray(v, float) for v in (x, rho, om))
    nu = np.broadcast_to(np.asarray(nu, int), x.shape)
    K = len(x)
    cv = curve
    gi = omega_index(om)
    rows = np.empty((K, NMU))
    R0 = np.empty(K)
    for key in set(zip(gi.tolist(), nu.tolist())):
        sel = (gi == key[0]) & (nu == key[1])
        r, R = table(key[0], key[1])
        rows[sel] = r
        R0[sel] = R
    half = rho * (R0 + 0.5)
    npts = np.ceil(2 * half / step).astype(int) + 1
    lo_out = np.full(K, np.nan)
    hi_out = np.full(K, np.nan)
    order = np.argsort(npts)
    start = 0
    while start < K:  # chunks of tasks with similar scan lengths
        end = start + 1
        while end < K and (end - start + 1) * npts[order[end]] <= max_points:
            end += 1
        idx = order[start:end]
        start = end
        P = int(npts[idx].max())
        k = len(idx)
        xs, rs, os_, rw, ns = x[idx, None], rho[idx, None], om[idx, None], rows[idx], nu[idx, None]
        mu0 = x[idx] - half[idx]
        mu = mu0[:, None] + step * np.arange(P)[None, :]
        ok = _accept(mu, xs, rs, os_, rw, ns, cv) & (np.arange(P)[None, :] < npts[idx][:, None])
        anyok = ok.any(1)
        i0 = np.argmax(ok, 1)
        i1 = P - 1 - np.argmax(ok[:, ::-1], 1)
        lo = mu[np.arange(k), i0]
        hi = mu[np.arange(k), i1]
        # refine: boundary between a rejected point (one step outside) and the accepted end point
        need_lo = anyok & (i0 > 0)
        need_hi = anyok & (i1 < npts[idx] - 1)
        a_l, b_l = lo - step, lo.copy()  # a rejected, b accepted
        a_h, b_h = hi + step, hi.copy()
        for _ in range(nbis):
            m_l = (a_l + b_l) / 2
            m_h = (a_h + b_h) / 2
            acc = _accept(np.column_stack([m_l, m_h]), xs, rs, os_, rw, ns, cv)
            acc_l, acc_h = acc[:, 0], acc[:, 1]
            b_l = np.where(acc_l, m_l, b_l)
            a_l = np.where(acc_l, a_l, m_l)
            b_h = np.where(acc_h, m_h, b_h)
            a_h = np.where(acc_h, a_h, m_h)
        lo = np.where(need_lo, b_l, lo)
        hi = np.where(need_hi, b_h, hi)
        lo_out[idx] = np.where(anyok, lo, np.nan)
        hi_out[idx] = np.where(anyok, hi, np.nan)
    return lo_out, hi_out
