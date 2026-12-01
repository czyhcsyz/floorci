"""Two layers of checks.

Validity (always on): inputs for which the method is defined.
Tested range: average 0.80-0.99, average - floor <= 1 - average, at least 10 labels in every task, at least 33
tasks.  Outside it the call is refused unless allow_untested=True, which issues an UntestedRangeWarning.
"""

import warnings

import numpy as np

AVG_MIN, AVG_MAX = 0.80, 0.99
N_MIN_TESTED = 10
K_MIN_TESTED = 33
N_MIN = 5  # the paper's boundedness theorem needs n - 1 > 3 under the t(3) reference
K_MIN = 3  # the leave-one-out and leave-two-out steps need at least three tasks
GMAX = 0.9995


class UntestedRangeWarning(UserWarning):
    pass


def check_levels(average, floor):
    for name, v in (('average', average), ('floor', floor)):
        if not isinstance(v, (int, float, np.floating, np.integer)) or not np.isfinite(v):
            raise ValueError(f'{name} must be a number, got {v!r}')
        if not (0.0 < v < 1.0):
            raise ValueError(f'{name} must lie strictly between 0 and 1, got {v}')
    if floor > average + 1e-12:
        raise ValueError(f'floor {floor} is above the average {average}')
    if average >= GMAX:
        raise ValueError(f'average must be below {GMAX}, got {average}')


def tasks_named(names, mask):
    """'3 task(s) (a, b, c)', listing at most five names."""
    t = [str(names[i]) for i in np.flatnonzero(mask)]
    return f"{len(t)} task(s) ({', '.join(t[:5])}{', ...' if len(t) > 5 else ''})"


def check_tasks(n, N, K, names):
    """n, N: labelled and total items per task (arrays); names: task names."""
    if K < K_MIN:
        raise ValueError(f'at least {K_MIN} tasks are needed, got {K}')
    if np.any(n < 2):
        raise ValueError(f'{tasks_named(names, n < 2)} have fewer than 2 labels')
    if np.any(n >= N):
        raise ValueError(
            f'{tasks_named(names, n >= N)} have every item labelled; at least one unlabelled item per task '
            f'is needed (labels are a sample from the task\'s items)'
        )
    if np.any(n < N_MIN):
        raise ValueError(
            f'{tasks_named(names, n < N_MIN)} have fewer than {N_MIN} labels; bounded intervals are guaranteed only '
            f'for n >= {N_MIN}'
        )


def tested_range_problems(average, floor, n, K, names=None):
    out = []
    if not (AVG_MIN - 1e-12 <= average <= AVG_MAX + 1e-12):
        out.append(f'average {average} outside the tested range {AVG_MIN}-{AVG_MAX}')
    alpha, eps = 1.0 - average, average - floor
    if eps > alpha + 1e-12:
        out.append(f'average - floor = {eps:.4g} exceeds 1 - average = {alpha:.4g} (tested only up to equality)')
    n = np.atleast_1d(n)
    if n.min() < N_MIN_TESTED:
        few = n < N_MIN_TESTED
        who = tasks_named(names, few) if names is not None else f'{int(few.sum())} task(s)'
        out.append(
            f'{who} have fewer than {N_MIN_TESTED} labels (smallest: {int(n.min())}); tested only with at least '
            f'{N_MIN_TESTED}'
        )
    if K < K_MIN_TESTED:
        out.append(f'{K} tasks; tested only with at least {K_MIN_TESTED}')
    return out


def check_tested_range(average, floor, n, K, allow_untested=False, names=None):
    problems = tested_range_problems(average, floor, n, K, names)
    if problems and not allow_untested:
        raise ValueError(
            'outside the tested range: ' + '; '.join(problems) + '. Pass allow_untested=True to compute anyway.'
        )
    for p in problems:
        warnings.warn('outside the tested range: ' + p, UntestedRangeWarning, stacklevel=3)
    return problems
