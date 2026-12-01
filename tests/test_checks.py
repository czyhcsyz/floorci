"""Validity checks and the tested range.  No table is built: calls that pass the checks use an empty cache
with build_tables=False and stop at MissingTablesError."""

import warnings

import numpy as np
import pandas as pd
import pytest

import floorci
from floorci import MissingTablesError, UntestedRangeWarning
from floorci.example import synthetic_pool


@pytest.fixture
def pool():
    df, _ = synthetic_pool(K=40, n=20, N_range=(50, 80), seed=1)
    return df


def run(df, tmp_path, **kw):
    kw.setdefault('build_tables', False)
    return floorci.intervals(df, cache_dir=str(tmp_path / 'cache'), **kw)


def no_tables(tmp_path):
    d = tmp_path / 'cache' / 'tables'
    return not d.exists() or not any(p.suffix == '.npz' for p in d.iterdir())


# ---------------------------------------------------------------- validity (always on)
@pytest.mark.parametrize('average,floor', [(1.2, 0.9), (0.0, 0.0), (float('nan'), 0.9), (0.95, -0.1), (0.95, 1.0)])
def test_levels_must_be_probabilities(pool, tmp_path, average, floor):
    with pytest.raises(ValueError):
        run(pool, tmp_path, average=average, floor=floor, allow_untested=True)


def test_floor_above_average(pool, tmp_path):
    with pytest.raises(ValueError, match='above the average'):
        run(pool, tmp_path, average=0.90, floor=0.95, allow_untested=True)


def test_average_at_cap(pool, tmp_path):
    with pytest.raises(ValueError, match='below'):
        run(pool, tmp_path, average=0.9995, floor=0.99, allow_untested=True)


def test_missing_column(pool, tmp_path):
    with pytest.raises(ValueError, match='not found'):
        run(pool.drop(columns='score'), tmp_path)


def test_row_without_task(pool, tmp_path):
    df = pool.copy()
    df.loc[3, 'task'] = None
    with pytest.raises(ValueError, match='no task'):
        run(df, tmp_path)


def test_row_without_score(pool, tmp_path):
    df = pool.copy()
    df.loc[5, 'score'] = np.nan
    with pytest.raises(ValueError, match='judge score'):
        run(df, tmp_path)


def test_label_not_numeric(pool, tmp_path):
    df = pool.copy()
    df['label'] = df['label'].astype(object)
    i = df.index[df['label'].notna()][0]
    df.loc[i, 'label'] = 'good'
    with pytest.raises(ValueError, match='not finite'):
        run(df, tmp_path)


def test_too_few_tasks(pool, tmp_path):
    df = pool[pool['task'].isin(pool['task'].unique()[:2])]
    with pytest.raises(ValueError, match='at least 3 tasks'):
        run(df, tmp_path, allow_untested=True)


def _set_labels(df, task, k):
    """keep the first k labels of `task`, drop the others"""
    df = df.copy()
    rows = df.index[(df['task'] == task) & df['label'].notna()]
    df.loc[rows[k:], 'label'] = np.nan
    return df


def test_task_with_one_label(pool, tmp_path):
    with pytest.raises(ValueError, match='fewer than 2'):
        run(_set_labels(pool, 'task_000', 1), tmp_path, allow_untested=True)


def test_task_fully_labelled(pool, tmp_path):
    df = pool.copy()
    sel = df['task'] == 'task_001'
    df.loc[sel, 'label'] = df.loc[sel, 'score'].round()
    with pytest.raises(ValueError, match='every item labelled'):
        run(df, tmp_path, allow_untested=True)


def test_task_with_four_labels(pool, tmp_path):
    with pytest.raises(ValueError, match='fewer than 5'):
        run(_set_labels(pool, 'task_002', 4), tmp_path, allow_untested=True)


def test_zero_one_labels_warn(pool, tmp_path):
    df = pool.copy()
    df['label'] = (df['label'] > 6).where(df['label'].notna()).astype(float)
    with pytest.warns(floorci.ZeroOneLabelWarning), pytest.raises(MissingTablesError):
        run(df, tmp_path)


def test_command_line_reports_refusal(pool, tmp_path, capsys):
    from floorci.__main__ import main

    f = tmp_path / 'pool.csv'
    pool[pool['task'].isin(pool['task'].unique()[:20])].to_csv(f, index=False)
    assert main([str(f), '--cache-dir', str(tmp_path / 'cache')]) == 2
    assert 'at least 33' in capsys.readouterr().err


def test_all_labels_equal(pool, tmp_path):
    df = pool.copy()
    df.loc[df['label'].notna(), 'label'] = 3.0
    with pytest.raises(ValueError, match='labels are equal'):
        run(df, tmp_path)


# ---------------------------------------------------------------- tested range: refused, or allowed with a warning
def test_in_range_reaches_tables_without_warning(pool, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter('error', UntestedRangeWarning)
        with pytest.raises(MissingTablesError):
            run(pool, tmp_path)
    assert no_tables(tmp_path)


@pytest.mark.parametrize(
    'kw,msg',
    [
        ({'average': 0.75, 'floor': 0.75}, 'average 0.75'),
        ({'average': 0.95, 'floor': 0.85}, 'exceeds'),
    ],
)
def test_levels_outside_tested_range(pool, tmp_path, kw, msg):
    with pytest.raises(ValueError, match='outside the tested range'):
        run(pool, tmp_path, **kw)
    with pytest.warns(UntestedRangeWarning, match=msg), pytest.raises(MissingTablesError):
        run(pool, tmp_path, allow_untested=True, **kw)
    assert no_tables(tmp_path)


def test_average_outside_slope_rule(pool, tmp_path):
    with pytest.warns(UntestedRangeWarning), pytest.raises(ValueError, match='no slope rule'):
        run(pool, tmp_path, average=0.75, floor=0.70, allow_untested=True)


def test_few_labels_outside_tested_range(pool, tmp_path):
    df = _set_labels(pool, 'task_003', 8)
    with pytest.raises(ValueError, match='at least 10'):
        run(df, tmp_path)
    with pytest.warns(UntestedRangeWarning, match='at least 10'), pytest.raises(MissingTablesError):
        run(df, tmp_path, allow_untested=True)


def test_few_tasks_outside_tested_range(pool, tmp_path):
    df = pool[pool['task'].isin(pool['task'].unique()[:20])]
    with pytest.raises(ValueError, match='at least 33'):
        run(df, tmp_path)
    with pytest.warns(UntestedRangeWarning, match='at least 33'), pytest.raises(MissingTablesError):
        run(df, tmp_path, allow_untested=True)


# ---------------------------------------------------------------- curve names and cached tables
def test_close_configurations_get_distinct_curves():
    from floorci.config import get_config
    from floorci.tables import curve_name

    a, b = get_config(0.94, 0.900001), get_config(0.94, 0.900002)
    assert a.curve != b.curve and curve_name(a.curve) != curve_name(b.curve)


def test_slope_source():
    from floorci.config import get_config

    assert get_config(0.95, 0.90).f == 0.45 and get_config(0.95, 0.90).slope_source == 'default'
    c = get_config(0.95, 0.925)
    assert c.f == 0.25 and c.slope_source == 'rule'  # a grid point of the rule: its tabulated value


def test_cached_table_with_other_parameters_is_refused(tmp_path):
    from floorci import TableCheckError
    from floorci import tables as T
    from floorci._regions import OMEGA_GRID
    from floorci.config import get_config

    tdir = T.table_dir(str(tmp_path / 'cache'))
    cfg = get_config(0.95, 0.90)
    fn = T.table_path(tdir, cfg.curve, 60, 19)
    a, f, L = cfg.curve
    np.savez(fn, r=np.zeros(801), R0=1.0, omega=OMEGA_GRID[60], nu=19, a=a, f=f, L=0.80)  # wrong floor
    with pytest.raises(TableCheckError, match='does not match'):
        T.verify_stored(tdir, cfg.curve, 60, 19)
    np.savez(fn, r=np.zeros(801), R0=1.0, omega=OMEGA_GRID[60], nu=19, a=a, f=f, L=L)
    T.verify_stored(tdir, cfg.curve, 60, 19)  # matching parameters pass


# ---------------------------------------------------------------- degenerate inputs: refused with a reason
def test_zero_reference_scale(tmp_path):
    rng = np.random.default_rng(3)
    rows = []
    for j in range(33):
        lab = np.full(20, np.nan)
        lab[:10] = 1.0 if j >= 3 else rng.integers(0, 2, 10)  # most tasks: all labels equal
        rows.append(pd.DataFrame({'task': f't{j}', 'score': rng.normal(j / 10, 1, 20), 'label': lab}))
    df = pd.concat(rows, ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)  # no division-by-zero warning on the way
        warnings.simplefilter('ignore', floorci.ZeroOneLabelWarning)
        with pytest.raises(ValueError, match='reference scale is zero'):
            run(df, tmp_path)
    assert no_tables(tmp_path)


def test_equal_judge_pool_means(pool, tmp_path):
    df = pool.copy()
    df['score'] = df['score'] - df.groupby('task')['score'].transform('mean')  # every pool mean is 0
    with pytest.raises(ValueError, match='mean scores are equal'):
        run(df, tmp_path)


# ---------------------------------------------------------------- input forms
def test_blank_text_labels_are_missing(pool):
    from floorci.adapter import to_tasks

    text = pool.assign(label=pool['label'].map(lambda v: '' if pd.isna(v) else str(v)))
    a, b = to_tasks(pool), to_tasks(text)
    assert a[0] == b[0]
    assert all(np.array_equal(x, y) for x, y in zip(a[2], b[2]))


def test_command_line_unreadable_file(tmp_path, capsys):
    from floorci.__main__ import main

    assert main([str(tmp_path / 'missing.csv')]) == 2
    assert 'cannot read' in capsys.readouterr().err


def test_refusals_name_the_tasks(pool, tmp_path):
    with pytest.raises(ValueError, match=r'1 task\(s\) \(task_004\) have fewer than 2 labels'):
        run(_set_labels(pool, 'task_004', 1), tmp_path)
    with pytest.raises(ValueError, match=r'\(task_002\) have fewer than 10 labels'):
        run(_set_labels(pool, 'task_002', 8), tmp_path)


def test_text_label_shown_in_refusal(pool, tmp_path):
    df = pool.copy()
    df['label'] = df['label'].astype(object)
    df.loc[df.index[df['label'].notna()][:2], 'label'] = 'yes'
    with pytest.raises(ValueError, match="e.g. 'yes'"):
        run(df, tmp_path)


@pytest.mark.parametrize('kw', [{'n_jobs': 0}, {'n_jobs': 2.5}, {'progress': 'yes'}])
def test_bad_build_options(pool, tmp_path, kw):
    with pytest.raises(ValueError):
        run(pool, tmp_path, **kw)


def test_command_line_version_and_column_hint(pool, tmp_path, capsys):
    from floorci import __version__
    from floorci.__main__ import main

    with pytest.raises(SystemExit) as e:
        main(['--version'])
    assert e.value.code == 0 and capsys.readouterr().out.strip() == f'floorci {__version__}'
    f = tmp_path / 'pool.csv'
    pool.rename(columns={'label': 'human'}).to_csv(f, index=False)
    assert main([str(f)]) == 2
    assert '--label' in capsys.readouterr().err


def test_default_threads_capped(monkeypatch):
    from floorci import tables

    monkeypatch.setattr(tables, 'available_cores', lambda: 64)
    monkeypatch.setattr(tables, '_scipy_threadsafe', lambda: True)
    assert tables.n_threads(None) == 8 and tables.n_threads(-1) == 64 and tables.n_threads(3) == 3
    monkeypatch.setattr(tables, '_scipy_threadsafe', lambda: False)
    assert tables.n_threads(None) == 1 and tables.n_threads(-1) == 1
