"""Synthetic evaluation data for the example and the tests."""

import numpy as np
import pandas as pd


def synthetic_pool(K=60, n=20, N_range=(150, 400), bias_sd=0.1, seed=0):
    """K tasks; every item has a judge score, n items per task have a human label.

    Task means vary across tasks; the judge is noisy and biased by a task-specific amount with standard deviation
    bias_sd.  Labels are on a 0-10 scale in steps of 0.5.  With a larger bias_sd (e.g. 0.3) the centre borrowed
    from the other tasks helps less and the intervals come out wider than the symmetric ones."""
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(K):
        N = int(rng.integers(N_range[0], N_range[1] + 1))
        mu = rng.normal(6.0, 1.0)
        bias = rng.normal(0.0, bias_sd)
        y = np.clip(np.round(2 * (mu + rng.normal(0.0, 1.2, N))) / 2, 0.0, 10.0)
        h = y + bias + rng.normal(0.0, 0.8, N)
        lab = np.full(N, np.nan)
        pick = rng.choice(N, size=n, replace=False)
        lab[pick] = y[pick]
        rows.append(pd.DataFrame({'task': f'task_{j:03d}', 'score': h, 'label': lab, 'truth': y}))
    df = pd.concat(rows, ignore_index=True)
    truth = df.groupby('task', sort=False)['truth'].mean()
    return df.drop(columns='truth'), truth
