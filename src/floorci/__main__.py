"""Command line: floorci data.csv -o intervals.csv

The input CSV has one row per item, with a task column, a judge-score column and a label column that is empty
for unlabelled items.  The output CSV has one row per task (columns as in Result.table); the summary goes to
standard error.
"""

import argparse
import sys
import warnings

import pandas as pd

from . import __version__
from .api import intervals


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='floorci', description='Per-task intervals with a coverage floor and a batch-average target.'
    )
    ap.add_argument('csv', help='input CSV, one row per item')
    ap.add_argument('-o', '--out', help='output CSV (default: print to standard output)')
    ap.add_argument('--task', default='task', help='task column (default: task)')
    ap.add_argument('--score', default='score', help='judge-score column (default: score)')
    ap.add_argument('--label', default='label', help='label column, empty where unlabelled (default: label)')
    ap.add_argument('--floor', type=float, default=0.90, help='coverage floor per task (default: 0.90)')
    ap.add_argument('--average', type=float, default=0.95, help='batch-average target (default: 0.95)')
    ap.add_argument('--label-step', type=float, default=None, help='label resolution (default: smallest gap)')
    ap.add_argument('--cache-dir', default=None, help='table cache (default: ~/.cache/floorci)')
    ap.add_argument('--allow-untested', action='store_true', help='compute outside the tested range')
    ap.add_argument(
        '--jobs',
        type=int,
        default=None,
        help='threads for building tables (default: available cores, at most 8; -1: all)',
    )
    ap.add_argument('--version', action='version', version=f'floorci {__version__}')
    a = ap.parse_args(argv)

    try:
        df = pd.read_csv(a.csv)
    except (OSError, ValueError) as e:
        print(f'floorci: cannot read {a.csv}: {e}', file=sys.stderr)
        return 2
    with warnings.catch_warnings():
        warnings.simplefilter('always')
        warnings.showwarning = lambda m, c, *rest, **kw: print(f'warning: {m}', file=sys.stderr)
        try:
            res = intervals(
                df,
                task=a.task,
                score=a.score,
                label=a.label,
                floor=a.floor,
                average=a.average,
                cache_dir=a.cache_dir,
                label_step=a.label_step,
                allow_untested=a.allow_untested,
                n_jobs=a.jobs,
                progress=lambda m: print(m, file=sys.stderr),
            )
        except (ValueError, RuntimeError) as e:
            hint = ' (name the columns with --task, --score and --label)' if str(e).startswith('column ') else ''
            print(f'floorci: {e}{hint}', file=sys.stderr)
            return 2
    print(res.summary, file=sys.stderr)
    if a.out:
        res.table.to_csv(a.out, index=False)
    else:
        res.table.to_csv(sys.stdout, index=False)
    return 0


if __name__ == '__main__':
    sys.exit(main())
