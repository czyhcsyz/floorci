"""Intervals on a fixed synthetic pool, compared with stored reference values (default settings)."""

import os

import numpy as np
import pandas as pd

import floorci
from floorci.example import synthetic_pool

REF = os.path.join(os.path.dirname(__file__), 'data', 'reference_default.csv')
NUM = ['lower', 'upper', 'sym_lower', 'sym_upper', 'base_estimate', 'base_se', 'centre', 'tau', 'ppi_weight']


def test_matches_reference(tmp_path):
    df, _ = synthetic_pool(K=40, n=20, seed=3)
    res = floorci.intervals(df, cache_dir=str(tmp_path / 'cache'))
    ref = pd.read_csv(REF)
    t = res.table
    assert list(t['task']) == list(ref['task'])
    assert np.array_equal(t['fallback'].to_numpy(), ref['fallback'].to_numpy())
    for c in NUM:
        np.testing.assert_allclose(t[c].to_numpy(), ref[c].to_numpy(), rtol=0, atol=1e-9, err_msg=c)
    assert res.config['slope_source'] == 'default' and res.config['f'] == 0.45


def test_threads_do_not_change_tables(tmp_path, capsys):
    df, _ = synthetic_pool(K=40, n=20, seed=3)
    one = floorci.intervals(df, cache_dir=str(tmp_path / 'one'), n_jobs=1)
    err = capsys.readouterr().err
    assert err.count('building') == 1 and 'lookup tables' in err
    msgs = []
    two = floorci.intervals(df, cache_dir=str(tmp_path / 'two'), n_jobs=2, progress=msgs.append)
    assert len(two.tables_built) >= 2 and len(msgs) == 1 + len(two.tables_built)
    d1, d2 = tmp_path / 'one' / 'tables', tmp_path / 'two' / 'tables'
    files = sorted(f for f in os.listdir(d1) if f.endswith('.npz'))
    assert files == sorted(f for f in os.listdir(d2) if f.endswith('.npz'))
    for f in files:
        with np.load(d1 / f) as a, np.load(d2 / f) as b:
            assert all(np.array_equal(a[k], b[k]) for k in a.files), f
    pd.testing.assert_frame_equal(one.table, two.table, check_exact=True)
    floorci.intervals(df, cache_dir=str(tmp_path / 'three'), progress=False)
    assert capsys.readouterr().err == ''
