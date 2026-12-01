"""Long table of items (all tasks) -> per-task inputs of the computation.

One row per item: the task it belongs to, the judge's score (required on every row: the mean score over all of
a task's items enters the estimate) and the human label (missing for unlabelled items).  For task j the
computation takes (y_j, h_j) over the task's N_j items and the indices of the n_j labelled items; it reads y only
at those indices, so unlabelled labels are passed as NaN.
"""

import numpy as np
import pandas as pd


def _rows(df, mask):
    r = [str(i) for i in df.index[np.asarray(mask)][:5]]
    return f"row{'s' if len(r) > 1 else ''} {', '.join(r)}{' ...' if int(np.sum(mask)) > 5 else ''}"


def to_tasks(df, task='task', score='score', label='label'):
    """Returns (names, groups, idx): task names in order of first appearance, [(y, h)] per task, and the labelled
    indices per task (in row order)."""
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    for c in (task, score, label):
        if c not in df.columns:
            raise ValueError(f'column {c!r} not found; columns are {list(df.columns)}')
    if df[task].isna().any():
        raise ValueError(f'{int(df[task].isna().sum())} row(s) have no task ({_rows(df, df[task].isna())})')
    h_all = pd.to_numeric(df[score], errors='coerce').to_numpy(float)
    bad = ~np.isfinite(h_all)
    if bad.any():
        raise ValueError(f'{int(bad.sum())} row(s) have no finite judge score ({_rows(df, bad)}); every item needs one')
    lab = df[label]
    if lab.dtype == object or pd.api.types.is_string_dtype(lab):
        lab = lab.where(~lab.astype(str).str.strip().isin(['', 'nan', 'NaN', 'NA', 'None']) | lab.isna(), np.nan)
    y_all = pd.to_numeric(lab, errors='coerce').to_numpy(float)
    nonnum = lab.notna().to_numpy() & ~np.isfinite(y_all)
    if nonnum.any():
        ex = ', '.join(repr(v) for v in pd.unique(lab[nonnum])[:3])
        raise ValueError(
            f'{int(nonnum.sum())} label(s) are present but not finite numbers (e.g. {ex}; {_rows(df, nonnum)})'
        )
    codes, names = pd.factorize(df[task], sort=False)
    order = np.argsort(codes, kind='stable')  # rows grouped by task, row order kept within a task
    bounds = np.searchsorted(codes[order], np.arange(len(names) + 1))
    groups, idx = [], []
    for j in range(len(names)):
        rows = order[bounds[j] : bounds[j + 1]]
        y, h = y_all[rows].copy(), h_all[rows].copy()
        groups.append((y, h))
        idx.append(np.flatnonzero(np.isfinite(y)))
    return list(names), groups, idx


def smallest_label_gap(groups, idx):
    """Smallest positive difference between distinct observed labels (all tasks together)."""
    v = np.unique(np.concatenate([y[d] for (y, h), d in zip(groups, idx)]))
    if v.size < 2:
        raise ValueError('all observed labels are equal; the method needs labels that vary')
    return float(np.min(np.diff(v)))
