"""Short text summary of a run."""


def _list(names, k=10):
    names = [str(x) for x in names]
    return ', '.join(names[:k]) + (f' and {len(names) - k} more' if len(names) > k else '')


def _span(v):
    return f'{int(v.min())}' if v.min() == v.max() else f'{int(v.min())}-{int(v.max())}'


def make_summary(cfg, table, problems):
    n, N = table['n_labels'].to_numpy(), table['n_items'].to_numpy()
    lines = [
        (
            f'floorci: floor {cfg.floor:g}, average {cfg.average:g} (slope {cfg.f:.3g}); {len(table)} tasks, '
            f'{_span(n)} labels and {_span(N)} items per task.'
        )
    ]
    fb = table.loc[table['fallback'], 'task'].tolist()
    if fb:
        lines.append(f'Fallback standard error (labels or residuals all equal) for {len(fb)} task(s): {_list(fb)}.')
    emp = table.loc[table['lower'].isna(), 'task'].tolist()
    if emp:
        lines.append(f'Empty interval for {len(emp)} task(s): {_list(emp)}.')
    w = ((table['upper'] - table['lower']) / (table['sym_upper'] - table['sym_lower'])).dropna()
    if len(w):
        lines.append(
            f'Width: on average {w.mean():.2f} times the symmetric {100 * cfg.floor:g}% interval (sym_lower, '
            f'sym_upper); {int((w > 1).sum())} of {len(w)} tasks wider.'
        )
    if problems:
        lines.append('Outside the tested range: ' + '; '.join(problems) + '.')
    return '\n'.join(lines)
