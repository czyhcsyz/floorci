"""Region tables: found in the cache directory or built there, with checks.

A task's interval uses one table: the one for its coverage curve, its n - 1 and the grid point nearest to its
omega = tau~/s~.  Missing tables are built before any interval is computed, and each new table is checked:
  * likelihood-ratio check: for every 4th grid mu the stored region is the superlevel set {t : l(t) >= l(a)} of
    l = log f_nu - log g_mu, and no endpoint reaches the bound of the search;
  * mass check: the t_nu mass of every stored region equals the target coverage recomputed from (a, f, L).
A table that fails is saved with the suffix .failed and the call raises TableCheckError.  A table already in the
cache is used only if the curve, n - 1 and grid point stored in it are the ones the call needs.
"""

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import scipy
from scipy.stats import t as tdist

from ._invert import omega_index
from ._regions import GMAX, MU, OMEGA_GRID, RegionTable

SL_EVERY, SL_NPTS, SL_TOL = 4, 2001, 1e-9
MASS_TOL = 1e-8


class TableCheckError(RuntimeError):
    pass


class MissingTablesError(RuntimeError):
    pass


def default_cache_dir():
    return os.environ.get('FLOORCI_CACHE') or os.path.join(os.path.expanduser('~'), '.cache', 'floorci')


def table_dir(cache_dir=None):
    """real path of the table directory under cache_dir (created if missing)"""
    d = os.path.join(os.path.realpath(cache_dir or default_cache_dir()), 'tables')
    os.makedirs(d, exist_ok=True)
    return d


def curve_name(curve):
    """Name of a coverage curve (a, f, L): its rounded values and a hash of the exact ones, so that two curves never
    share a name or a cached table."""
    a, f, L = (float(v) for v in curve)
    h = hashlib.sha256(repr((a, f, L)).encode()).hexdigest()[:8]
    return f'a{a:.4g}_f{f:.4g}_L{L:.4g}_{h}'


def table_path(tdir, curve, gi, nu):
    return os.path.join(tdir, f'{curve_name(curve)}_nu{int(nu)}_g{int(gi):03d}.npz')


_mem = {}


def loader(tdir, curve):
    """table(gi, nu) -> (r, R0), read from the cache directory (kept in memory once read)."""

    def table(gi, nu):
        fn = table_path(tdir, curve, gi, nu)
        if fn not in _mem:
            if not os.path.exists(fn):
                raise RuntimeError(
                    f'table {os.path.basename(fn)} is missing (internal error: tables are built '
                    f'before the intervals are computed)'
                )
            with np.load(fn, allow_pickle=False) as d:
                _mem[fn] = (d['r'].astype(float), float(d['R0']))
        return _mem[fn]

    return table


def needed(tdir, curve, omega, nu):
    """[(grid index, nu)] the call will read, and those missing from the cache."""
    gi = omega_index(np.asarray(omega, float))
    nu = np.broadcast_to(np.asarray(nu, int), gi.shape)
    need = sorted(set(zip(gi.tolist(), nu.tolist())))
    missing = [(g, v) for g, v in need if not os.path.exists(table_path(tdir, curve, g, v))]
    return need, missing


def _bound(nu):
    return float(tdist.ppf(1 - 1e-13, nu))


def superlevel_check(T):
    R = T.R0 + 2.0
    tt = np.linspace(-R, R, SL_NPTS)
    h = tt[1] - tt[0]
    min_in, max_out, n_bad = np.inf, -np.inf, 0
    for k in range(0, len(MU), SL_EVERY):
        m = MU[k]
        a, b = T.a[k], T.b[k]
        ell = T.ell(np.full(tt.shape, m), tt)
        la, lb = T.ell(np.array([m, m]), np.array([a, b]))
        inside = (tt > a + h) & (tt < b - h)
        outside = (tt < a - h) | (tt > b + h)
        din = float(np.min(ell[inside] - min(la, lb))) if inside.any() else np.inf
        dout = float(np.max(ell[outside] - max(la, lb))) if outside.any() else -np.inf
        min_in, max_out = min(min_in, din), max(max_out, dout)
        n_bad += int(din < -SL_TOL or dout > SL_TOL)
    return {'sl_min_inside': min_in, 'sl_max_outside': max_out, 'sl_bad_mu': n_bad}


def mass_check(T, curve, nu):
    a, f, L = curve
    dist = tdist(int(nu))
    g = np.minimum(GMAX, np.maximum(L, 1 - a + f * a * (1 - MU**2 / T.omega**2)))
    m = dist.cdf(T.b) - dist.cdf(T.a)
    return {'mass_max_err': float(np.max(np.abs(m - g))), 'r_in_unit': bool(np.all((T.r >= 0) & (T.r <= 1)))}


def build_one(tdir, curve, gi, nu):
    a, f, L = curve
    fn = table_path(tdir, curve, gi, nu)
    T = RegionTable(OMEGA_GRID[gi], int(nu), f=f, L=L, a=a)
    bound = _bound(nu)
    rec = dict(
        file=os.path.basename(fn), R0=float(T.R0), bound=bound, **superlevel_check(T), **mass_check(T, (a, f, L), nu)
    )
    bad = (
        rec['sl_bad_mu'] > 0
        or rec['R0'] >= bound * (1 - 1e-9)
        or rec['mass_max_err'] > MASS_TOL
        or not rec['r_in_unit']
    )
    rec['failed'] = bool(bad)
    out = fn + '.failed' if bad else fn
    tmp = out + f'.{os.getpid()}.tmp.npz'
    np.savez(
        tmp,
        r=T.r,
        R0=T.R0,
        omega=OMEGA_GRID[gi],
        nu=nu,
        a=a,
        f=f,
        L=L,
        bound=bound,
        sl_bad_mu=rec['sl_bad_mu'],
        sl_min_inside=rec['sl_min_inside'],
        sl_max_outside=rec['sl_max_outside'],
        mass_max_err=rec['mass_max_err'],
    )
    os.replace(tmp, out)
    return rec


def _log(tdir, rec):
    with open(os.path.join(tdir, 'table_checks.jsonl'), 'a') as fh:
        fh.write(json.dumps(rec) + '\n')


def verify_stored(tdir, curve, gi, nu):
    """Raise TableCheckError unless the cached table stores the curve, nu and grid point it is named for."""
    fn = table_path(tdir, curve, gi, nu)
    a, f, L = curve
    want = {'a': a, 'f': f, 'L': L, 'nu': float(nu), 'omega': float(OMEGA_GRID[gi])}
    with np.load(fn, allow_pickle=False) as d:
        got = {k: float(d[k]) for k in want if k in d.files}
    bad = {k: (got.get(k), v) for k, v in want.items() if k not in got or abs(got[k] - v) > 1e-12}
    if bad:
        raise TableCheckError(
            f'cached table {os.path.basename(fn)} does not match the call (stored, needed): {bad}; '
            f'remove it or use another cache_dir'
        )


def available_cores():
    if hasattr(os, 'process_cpu_count'):
        n = os.process_cpu_count()
    elif hasattr(os, 'sched_getaffinity'):
        n = len(os.sched_getaffinity(0))
    else:
        n = os.cpu_count()
    return max(1, n or 1)


def _scipy_threadsafe():
    """SciPy's special functions (t quantiles among them) can be called from several threads only from 1.13 on;
    before, part of them kept internal state between calls."""
    try:
        return tuple(int(x) for x in scipy.__version__.split('.')[:2]) >= (1, 13)
    except ValueError:
        return False


DEFAULT_MAX_THREADS = 8


def n_threads(n_jobs):
    """Threads for building tables: n_jobs; for None the available cores up to 8, for -1 all of them.  One thread
    with SciPy before 1.13."""
    integer = isinstance(n_jobs, (int, np.integer)) and not isinstance(n_jobs, bool)
    if n_jobs is not None and not (integer and (n_jobs >= 1 or n_jobs == -1)):
        raise ValueError(f'n_jobs must be a positive integer, -1 or None, got {n_jobs!r}')
    if not _scipy_threadsafe():
        return 1
    if n_jobs is None:
        return min(DEFAULT_MAX_THREADS, available_cores())
    return available_cores() if n_jobs == -1 else int(n_jobs)


def _about(seconds):
    if seconds < 60:
        return f'about {max(5, 5 * round(seconds / 5))} s'
    return f'about {max(1, round(seconds / 60))} min'


def ensure(tdir, curve, omega, nu, build=True, n_jobs=None, announce=None, progress=None):
    """Make sure every table the call needs is in the cache and matches it; returns the list of build records.

    Missing tables are built on n_jobs threads (each table is built by the same code whichever thread builds it).
    announce receives one line before building starts; progress one line per table built."""
    need, missing = needed(tdir, curve, omega, nu)
    for g, v in need:
        if (g, v) not in missing:
            verify_stored(tdir, curve, g, v)
    if missing and not build:
        names = [os.path.basename(table_path(tdir, curve, g, v)) for g, v in missing]
        raise MissingTablesError(
            f'{len(missing)} table(s) missing from {tdir} and build_tables=False: '
            + ', '.join(names[:5])
            + (' ...' if len(names) > 5 else '')
        )
    if not missing:
        return []
    k = len(missing)
    jobs = min(n_threads(n_jobs), k)
    if announce:
        on = f' on {jobs} threads' if jobs > 1 else ''
        announce(
            f'floorci: building {k} lookup table{"s" if k > 1 else ""}{on}, {_about(2.0 * math.ceil(k / jobs))}. '
            f'This is done once: the tables are kept in {tdir} for later runs.'
        )
    recs = {}

    def done(gv, rec):
        _log(tdir, rec)
        recs[gv] = rec
        if progress:
            progress(f'built table {len(recs)} of {k} (n = {gv[1] + 1}, grid point {gv[0]})')
        if rec['failed']:
            raise TableCheckError(f'table {rec["file"]} failed a check: {rec}')

    if jobs == 1:
        for g, v in missing:
            done((g, v), build_one(tdir, curve, g, v))
    else:
        ex = ThreadPoolExecutor(max_workers=jobs)
        try:
            futures = {ex.submit(build_one, tdir, curve, g, v): (g, v) for g, v in missing}
            for fu in as_completed(futures):
                done(futures[fu], fu.result())
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown(wait=True)
    return [recs[gv] for gv in missing]
