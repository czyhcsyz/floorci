<div align="center">

<h1>floorci</h1>

<p><b>Borrow strength across tasks, with a floor for each.</b></p>

[![tests](https://github.com/czyhcsyz/floorci/actions/workflows/tests.yml/badge.svg)](https://github.com/czyhcsyz/floorci/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Quick start](#-quick-start) | [Examples](examples/) | [Compare](#-compared-with-other-approaches) | [Options](#-options) | [How it works](#-how-it-works) | [Limitations](#-assumptions-and-limitations)

</div>

floorci is a Python package for estimating average human ratings in many evaluation tasks at once. It combines
human labels on a subset of items with judge scores (for example, from an LLM) available for every item, and returns
one confidence interval per task.

Choose a coverage floor for each task and a higher target for the coverage averaged over tasks; the defaults are 90%
and 95%.

## ✨ Key features

* 📉 **Shorter intervals by borrowing strength.** Each task borrows from the judge's scores and from the other tasks;
  when the judge tracks the task means, intervals tend to be shorter than task-by-task symmetric intervals.
* 🧱 **No task left behind.** Every task keeps its coverage floor under the
  [stated assumptions](#-assumptions-and-limitations), even far from its predicted centre, while the average over tasks
  aims higher.
* 🧩 **One call, ready-to-use defaults.** Pass a table of items and get one interval per task, with the usual
  symmetric interval alongside for comparison. The coverage curve's slope is selected automatically.

## 🔍 Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview_dark.png">
  <img alt="floorci overview in three panels. 1: one task's interval combines a few human labels with an AI judge's scores on every item and leans toward a centre learned from the other tasks; near the centre it is shorter than the task-by-task interval, and for a far task it still covers the truth. 2: the defaults, a 90% floor for each task and 95% on average; tasks near the centre get more coverage. 3: on four real datasets, floorci covers far tasks at least as well as borrowing with no floor, and is shorter than task by task on three of the four." src="docs/overview_light.png">
</picture>

<sub>Panel 3 uses two sets of Chatbot Arena comparisons, ANES feeling thermometers and Amazon reviews.</sub>

## 🧭 Compared with other approaches

| | Task by task | FAB intervals | Borrowing, no floor | floorci |
| --- | :---: | :---: | :---: | :---: |
| Borrows a centre from the other tasks | No | Yes | Yes | Yes |
| Coverage target for each task | Yes | Yes | No | Yes, the floor |
| Coverage target for the average over tasks | Same as each task | Same as each task | Yes | Yes, higher than the floor |

*Task by task*: the symmetric interval, estimate ± t × standard error, at the floor level. *FAB intervals*
(frequentist, assisted by Bayes; Yu and Hoff, 2018), including a prediction-powered version (Cortinovis and Caron,
2025), lean toward a centre and keep the same coverage for every task. *Borrowing, no floor*: empirical Bayes
intervals that target only the coverage averaged over tasks, such as the robust intervals of Armstrong, Kolesár and
Plagborg-Møller (2022).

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

Inputs are checked before computation, and error messages identify the affected tasks or rows. Settings or data
outside the [tested range](#-assumptions-and-limitations) are refused by default. `allow_untested=True` relaxes the
tested-range checks and issues warnings; input validity checks and supported parameter limits still apply.

## 📤 Output

`res.table` has one row per task:

| column | meaning |
| --- | --- |
| `lower`, `upper` | the interval for the task's mean: the average human label over all its items, labelled or not |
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
| `allow_untested` | `False` | relax the tested-range checks, with warnings; validity checks and parameter limits still apply |
| `build_tables` | `True` | if `False`, a missing table raises `MissingTablesError` instead of being built |
| `n_jobs` | available cores, at most 8 | threads for building missing tables (`-1`: all cores); the results do not depend on it |
| `progress` | `None` | `None`: one line on standard error when tables are built; `False`: silent; a function (for example `print`): that line and one per table |

The command line has the same options (`--jobs` for `n_jobs`) except `build_tables` and `progress`; it reports
each table it builds. See `floorci --help`.

If decisions will be made task by task, raise `floor` toward `average`: every task's guarantee goes up, and tasks
far from their centre get wider intervals.

## 📊 Speed and memory

Lookup tables are built on first use and cached for later calls; tasks with different numbers of labels need more
of them. By default, up to eight tables are built in parallel. Memory use grows quadratically with the number of
tasks.

## 🧠 How it works

Each task's estimate combines its labels with the judge's scores on all its items (PPI++), with the judge's weight
estimated from the other tasks. Each task also borrows a **centre** from the other tasks: a leave-one-out
regression of their estimates on the judge's mean score in each task, evaluated at this task; the scale of its
error is estimated from the same tasks. Target coverage is highest for a task whose mean equals its centre and falls
with the squared distance between them, at a rate set by the slope f, down to the floor (middle panel of the
figure). The slope is set automatically: 0.45 for the default floor and average, and from a tabulated rule for other
values. The interval spans the candidate means whose acceptance region, read from a lookup table, contains the data,
so it leans toward the centre.

If the judge's scores do not track the task means, the centres are far off and the intervals can be wider than the
symmetric ones.

## 📐 Assumptions and limitations

Coverage guarantees assume that:

* tasks are defined before inspecting the evaluation results;
* tasks do not share items or annotators, and are independent;
* within each task, the labelled items are a simple random sample of its items;
* labels are numbers.

Under these conditions and a normal model for each task (label and judge score jointly normal over its items),
the floor holds for every task, whatever the other tasks look like; the average target holds as the number of tasks
grows. On real data both are approximate. Coverage can fall short for tasks far from their centre when labels are
0/1 with means near 0 or 1 (floorci warns) or are heavily skewed, as with the star ratings in the overview.

The tested range is averages from 0.80 to 0.99, a floor of at least 2 × average − 1, at least 10 labels per task
and at least 33 tasks.

## 🧪 Tests

```bash
pip install -e ".[test]"
pytest
```

The tests build a few lookup tables in temporary directories (about half a minute).

## 🤝 Contributing

Issues and pull requests are welcome. Please run the tests (`pytest`) before opening a pull request.

## 🔗 Citation

If you use floorci, please cite:

```bibtex
@software{huang2026floorci,
  author  = {Huang, Zhu},
  title   = {floorci: per-task intervals with a coverage floor and a batch-average target for LLM-judge evaluations},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/czyhcsyz/floorci}
}
```

## 📄 License

MIT
