<div align="center">

<h1>floorci</h1>

<p><b>Confidence intervals for many tasks with a few human labels each:<br>
a coverage floor for every task, and a higher coverage target on average.</b></p>

[![tests](https://github.com/czyhcsyz/floorci/actions/workflows/tests.yml/badge.svg)](https://github.com/czyhcsyz/floorci/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Quick start](#-quick-start) | [Examples](examples/) | [Options](#-options) | [Limitations](#-assumptions-and-limitations) | [How it works](#-how-it-works)

</div>

floorci computes confidence intervals for many tasks at once, when each task has a few human labels and a judge (for
example, an LLM) has scored every item. Under the [assumptions](#-assumptions-and-limitations), every task's
interval covers the task's mean with probability at least a **floor** (90% by default), and the coverage averaged over
the tasks reaches a higher **target** (95% by default).
A task's mean is the average human label over all of its items, labelled or not.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview_dark.png">
  <img alt="Overview in three panels. 1: one task's interval combines its human labels with the judge's scores and leans toward a centre borrowed from the other tasks. 2: with the default settings, tasks near their centre get more than 90% coverage and the farthest tasks keep the 90% floor. 3: on four real datasets, coverage held on chatbot votes and survey ratings and fell short on skewed star ratings." src="docs/overview_light.png">
</picture>

Each task borrows a **centre** from the other tasks: a prediction of its mean from the judge's mean score, fitted
on the other tasks. Its interval leans toward that centre. Tasks whose mean is close to their centre are covered
with more than the floor probability; tasks far from it keep the floor.

## ✨ Key features

* 📉 **Shorter when the judge is informative.** Intervals come out shorter than the usual symmetric interval
  (estimate ± t × standard error) when the judge tracks the task means, and wider when it does not.
* 🧩 **One call, one table.** A long table of items goes in (task, judge score, label); one row per task comes out,
  with the symmetric interval alongside. Also available from the command line.
* 🛑 **Refuses what it cannot handle.** Inputs for which the method is undefined or untested are refused, with a
  message naming the tasks or rows at fault.

## 📦 Installation

```bash
pip install git+https://github.com/czyhcsyz/floorci
```

Python 3.11 or newer, with NumPy, SciPy and pandas.

## 🚀 Quick start

```python
import floorci
from floorci.example import synthetic_pool

df, truth = synthetic_pool(K=60, n=20, seed=0)   # columns: task, score, label (NaN where unlabelled)
res = floorci.intervals(df, floor=0.90, average=0.95)
print(res.summary)
cols = ['task', 'lower', 'upper', 'sym_lower', 'sym_upper', 'centre', 'fallback']
print(res.table[cols].head(3).round(3).to_string(index=False))
```

```text
floorci: floor 0.9, average 0.95 (slope 0.45); 60 tasks, 20 labels and 151-396 items per task.
Width: on average 0.94 times the symmetric 90% interval (sym_lower, sym_upper); 9 of 60 tasks wider.
    task  lower  upper  sym_lower  sym_upper  centre  fallback
task_000  5.596  5.994      5.546      5.978   5.893     False
task_001  5.525  5.880      5.556      5.923   5.576     False
task_002  6.077  6.539      6.057      6.602   6.247     False
```

Or from the command line, with a CSV of the same shape:

```bash
floorci data.csv -o intervals.csv
```

The first run builds a few lookup tables and keeps them in `~/.cache/floorci` (see
[Speed and memory](#-speed-and-memory)). `examples/synthetic_example.py` runs the same example and checks the
intervals against the true task means.

## 📥 Input

One row per item, for all tasks:

| column | content |
| --- | --- |
| `task` | the task the item belongs to |
| `score` | the judge's score, on every row |
| `label` | the human label, missing for unlabelled items |

Other column names can be passed as `task=`, `score=`, `label=` (or `--task`, `--score`, `--label`).

## 📤 Output

`res.table` has one row per task:

| column | meaning |
| --- | --- |
| `lower`, `upper` | the interval |
| `sym_lower`, `sym_upper` | the symmetric interval at the floor level, for comparison |
| `base_estimate`, `base_se` | the task's own estimate (labels plus judge scores, PPI++) and its standard error |
| `centre`, `tau` | the centre borrowed from the other tasks and the estimated scale of its error |
| `ppi_weight` | weight of the judge scores in the estimate, estimated from the other tasks |
| `n_labels`, `n_items` | labelled items and all items of the task |
| `fallback` | the task's labels or residuals were all equal, so a fallback standard error was used |

`lower` and `upper` are NaN where a task's interval is empty (rare; the summary lists such tasks).

`res.summary` describes the run, including how the widths compare with the symmetric intervals. `res.config`
records the settings used (`floor`, `average`, the slope `f` and its `slope_source`, `label_step`, `cache_dir`, and
any departures from the tested range in `untested`); `res.tables_built` lists the tables this call built.

## 🔧 Options

`floorci.intervals(data, ...)` takes:

| argument | default | meaning |
| --- | --- | --- |
| `task`, `score`, `label` | `'task'`, `'score'`, `'label'` | column names |
| `floor` | `0.90` | coverage floor for every task |
| `average` | `0.95` | target for the coverage averaged over the tasks |
| `label_step` | smallest gap between observed labels | label resolution, used for the fallback standard error |
| `cache_dir` | `~/.cache/floorci` (or `$FLOORCI_CACHE`) | where the lookup tables are kept |
| `allow_untested` | `False` | compute outside the tested range, with a warning, instead of refusing |
| `build_tables` | `True` | if `False`, a missing table raises `MissingTablesError` instead of being built |
| `n_jobs` | available cores, at most 8 | threads for building missing tables (`-1`: all cores); the results do not depend on it |
| `progress` | `None` | `None`: one line on standard error when tables are built; `False`: silent; a function (for example `print`): that line and one per table |

The command line has the same options (`--jobs` for `n_jobs`) except `build_tables` and `progress`; it reports
each table it builds. See `floorci --help`.

If decisions will be made task by task, raise `floor` toward `average`: every task's guarantee goes up, and tasks
far from their centre get wider intervals.

## 📊 Speed and memory

The first run builds the lookup tables it needs, about two seconds each and up to eight at once, and keeps them for
later runs; tasks with different numbers of labels need more tables. With the tables cached, 1,000 tasks take under
a second. Memory grows with the square of the number of tasks.

## 📐 Assumptions and limitations

* The tasks are fixed in advance, not chosen after seeing the results.
* The tasks do not overlap and are independent: tasks that share items or annotators do not qualify.
* Within each task, the labelled items are a simple random sample of the task's items.
* Labels are numbers.

Under these conditions and a normal model for each task (label and judge score jointly normal over its items),
the floor holds for every task, whatever the other tasks look like; the average target holds as the number of tasks
grows. On real data both are approximate. Coverage can fall short for tasks far from their centre when labels are
0/1 with means near 0 or 1 (floorci warns) or are heavily skewed.

`intervals` refuses settings and data outside the tested range (averages from 0.80 to 0.99, a floor of at least
2 × average − 1, at least 10 labels per task and at least 33 tasks) unless `allow_untested=True`, and then warns.

## 🧠 How it works

Each task's estimate combines its labels with the judge's scores on all its items (PPI++), with the judge's weight
estimated from the other tasks. The centre is a leave-one-out regression of the other tasks' estimates on the
judge's mean score in each task, and the scale of its error is estimated from the same tasks. Target coverage is
highest for a task whose mean equals its centre and falls with the squared distance between them, at a rate set by
the slope f, down to the floor (middle panel of the figure). The slope is set automatically: 0.45 for the default
floor and average, and from a tabulated rule for other values. The interval spans the candidate means whose
acceptance region, read from a lookup table, contains the data.

The method and its proofs are in a paper under review.

## 🧪 Tests

```bash
pip install -e ".[test]"
pytest
```

The tests build a few lookup tables in temporary directories (about half a minute).

## 🤝 Contributing

Issues and pull requests are welcome. Please run the tests (`pytest`) before opening a pull request.

## 🔗 Citation

Paper under review; a citation will be added here when it is available.

## 📄 License

MIT
