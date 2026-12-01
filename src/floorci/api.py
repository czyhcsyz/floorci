"""Entry point: intervals(data, ...)."""

import os
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import stdtrit

from . import tables as _tables
from ._estimate import prep, suff
from ._invert import invert
from .adapter import smallest_label_gap, to_tasks
from .checks import check_levels, check_tasks, check_tested_range, tasks_named
from .config import get_config
from .summary import make_summary


class ZeroOneLabelWarning(UserWarning):
    pass


COLUMNS = [
    'task',
    'lower',
    'upper',
    'sym_lower',
    'sym_upper',
    'base_estimate',
    'base_se',
    'centre',
    'tau',
    'ppi_weight',
    'n_labels',
    'n_items',
    'fallback',
]


@dataclass
class Result:
    table: pd.DataFrame
    summary: str
    config: dict
    tables_built: list = field(default_factory=list)

    def __repr__(self):
        return self.summary


def _check_inputs(names, th, se, c, tau, sr):
    """Stop with a reason where the method is not defined, instead of dividing by zero."""

    bad = ~(np.isfinite(sr) & (sr > 0))
    if bad.any():
        raise ValueError(
            f'the reference scale is zero or undefined for {tasks_named(names, bad)}. It is a median of the other '
            f"tasks' residual spreads, and is zero when most tasks' labels (or residuals) are all "
            f'equal; the method is not defined for such data.'
        )
    for name, v, pos in (
        ('estimate', th, False),
        ('standard error', se, True),
        ('centre', c, False),
        ('error scale', tau, True),
    ):
        bad = ~np.isfinite(v) | ((v <= 0) if pos else False)
        if np.any(bad):
            raise ValueError(
                f'the {name} is not a finite{" positive" if pos else ""} number for {tasks_named(names, bad)}'
            )


def intervals(
    data,
    task='task',
    score='score',
    label='label',
    floor=0.90,
    average=0.95,
    cache_dir=None,
    label_step=None,
    allow_untested=False,
    build_tables=True,
    n_jobs=None,
    progress=None,
):
    """Per-task intervals with a coverage floor and a batch-average target.

    data: one row per item (a pandas DataFrame or a dict of columns): the task, the judge's score (every row)
        and the human label (missing where the item is unlabelled).
    floor: coverage floor for every task (default 0.90).
    average: target for the coverage averaged over the tasks (default 0.95).
    cache_dir: where lookup tables are kept (default ~/.cache/floorci, or $FLOORCI_CACHE).
    label_step: resolution of the labels, used when a task's labels are all equal (default: the smallest gap
        between observed labels).
    allow_untested: compute outside the tested range, with a warning, instead of refusing.
    build_tables: build missing tables (about 2 s each, done once per table); if False, a missing table raises
        MissingTablesError.
    n_jobs: threads used to build missing tables (default None: the available cores, at most 8; -1: all of them).
        The tables, and so the intervals, are the same whatever the number of threads.
    progress: None (default) prints one line to standard error when tables are built; False prints nothing; a
        callable receives that line and then one line per table built.

    Returns a Result with .table (one row per task, in order of first appearance), .summary and .config.
    """
    check_levels(average, floor)
    _tables.n_threads(n_jobs)
    if progress is None:
        announce, step = (lambda m: print(m, file=sys.stderr, flush=True)), None
    elif progress is False:
        announce = step = None
    elif callable(progress):
        announce = step = progress
    else:
        raise ValueError(f'progress must be None, False or a callable, got {progress!r}')
    names, groups, idx = to_tasks(data, task, score, label)
    n = np.array([len(d) for d in idx])
    N = np.array([len(y) for y, h in groups])
    K = len(names)
    check_tasks(n, N, K, names)
    problems = check_tested_range(average, floor, n, K, allow_untested, names)
    cfg = get_config(average, floor)

    tdir = _tables.table_dir(cache_dir)
    d = float(label_step) if label_step is not None else smallest_label_gap(groups, idx)
    if not (np.isfinite(d) and d > 0):
        raise ValueError(f'label_step must be a positive number, got {label_step!r}')
    observed = np.unique(np.concatenate([y[i] for (y, h), i in zip(groups, idx)]))
    if np.all(np.isin(observed, (0.0, 1.0))):
        warnings.warn(
            "the labels are 0/1. The floor can fail for tasks whose mean is near 0 or 1 and whose centre is far "
            "off (see Assumptions and limitations in the README).",
            ZeroOneLabelWarning,
            stacklevel=2,
        )

    S = suff(groups, idx)
    hp = S['hpool']
    if np.ptp(hp) <= 1e-12 * max(1.0, float(np.max(np.abs(hp)))):
        raise ValueError(
            "the judge's mean scores are equal across tasks, so the centre (a regression on them) cannot be formed"
        )
    try:
        with np.errstate(divide='ignore', invalid='ignore'):
            p = prep(S, d)
    except np.linalg.LinAlgError:
        raise ValueError("the centre's regression on the judge's mean scores is singular for these tasks") from None
    th, se, c, tau, sr, nu = p['theta_hat'], p['se_hat'], p['centre'], p['tau'], p['s_ref'], p['nu']
    _check_inputs(names, th, se, c, tau, sr)
    x, rho, om = (th - c) / sr, se / sr, tau / sr
    built = _tables.ensure(tdir, cfg.curve, om, nu, build=build_tables, n_jobs=n_jobs, announce=announce, progress=step)
    lo, hi = invert(x, rho, om, cfg.curve, nu, _tables.loader(tdir, cfg.curve))
    q = stdtrit(nu, 1.0 - (1.0 - cfg.floor) / 2.0)

    table = pd.DataFrame(
        {
            'task': names,
            'n_labels': n,
            'n_items': N,
            'base_estimate': th,
            'base_se': se,
            'ppi_weight': p['lam'],
            'centre': c,
            'tau': tau,
            'lower': c + sr * lo,
            'upper': c + sr * hi,
            'sym_lower': th - q * se,
            'sym_upper': th + q * se,
            'fallback': np.asarray(p['fallback'], bool),
        },
        columns=COLUMNS,
    )
    conf = {
        'floor': cfg.floor,
        'average': cfg.average,
        'f': cfg.f,
        'slope_source': cfg.slope_source,
        'label_step': d,
        'cache_dir': os.path.dirname(tdir),
        'untested': problems,
    }
    return Result(table, make_summary(cfg, table, problems), conf, built)
