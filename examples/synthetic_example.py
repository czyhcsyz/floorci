"""Run floorci on synthetic data: 60 tasks, 20 human labels each, a judge score on every item.

    python examples/synthetic_example.py [cache_dir]

The first run builds the tables it needs in the cache directory (default ~/.cache/floorci); later runs reuse them.
"""

import sys

import floorci
from floorci.example import synthetic_pool

df, truth = synthetic_pool(K=60, n=20, seed=0)
print(df.head(), '\n')

res = floorci.intervals(
    df,
    task='task',
    score='score',
    label='label',
    floor=0.90,
    average=0.95,
    cache_dir=sys.argv[1] if len(sys.argv) > 1 else None,
    progress=print,
)
print(res.summary, '\n')
t = res.table
print(t.head(10).to_string(index=False), '\n')

# synthetic data only: compare with the true task means
covered = (t['lower'] <= truth.loc[t['task']].to_numpy()) & (truth.loc[t['task']].to_numpy() <= t['upper'])
sym = (t['sym_lower'] <= truth.loc[t['task']].to_numpy()) & (truth.loc[t['task']].to_numpy() <= t['sym_upper'])
print(
    f'covered in this one draw: {covered.mean():.2f} of tasks (symmetric {res.config["floor"]:g} interval: '
    f'{sym.mean():.2f})'
)
print(f'mean width: {(t["upper"] - t["lower"]).mean():.3f} (symmetric: {(t["sym_upper"] - t["sym_lower"]).mean():.3f})')
