"""Coverage curves.

With floor L and average target 1 - alpha, the target coverage of a task whose centre is off by d, on the scale
tau of the centres' errors, is
    Gamma(d) = min{GMAX, max{L, 1 - alpha + f alpha (1 - d^2 / tau^2)}},
a parabola truncated at the floor (GMAX = 0.9995).  With tau known the batch average is at least 1 - alpha for
any slope f >= 0; f only changes the widths.  The slope is set automatically: 0.45 for the default floor 0.90 and
average 0.95, and otherwise from a rule tabulated on a grid of (alpha, eps/alpha), eps = average - floor
(data/f_grid.json): exact at grid points, interpolated linearly in eps/alpha and then in log alpha in between, and
capped so that the curve stays below GMAX.
"""

import json
import os
from dataclasses import dataclass

import numpy as np

from ._regions import GMAX

DEFAULT_AVERAGE, DEFAULT_FLOOR, DEFAULT_SLOPE = 0.95, 0.90, 0.45
_TOL = 1e-12
_GRID_TOL = 1e-9

_FGRID_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'f_grid.json')
_FGRID = None


@dataclass(frozen=True)
class Config:
    average: float
    floor: float
    f: float
    slope_source: str  # 'default' or 'rule'

    @property
    def alpha(self):
        return 1.0 - self.average

    @property
    def curve(self):
        """(a, f, L) of the coverage curve"""
        return (round(1.0 - self.average, 10), float(self.f), round(self.floor, 10))


def f_cap(alpha):
    """largest slope with 1 - alpha + f alpha <= GMAX"""
    return 1.0 - (1.0 - GMAX) / alpha


def _load_fgrid():
    global _FGRID
    if _FGRID is None:
        with open(_FGRID_FILE) as fh:
            raw = json.load(fh)['grid']
        _FGRID = {
            float(a): sorted([(0.0, 0.0)] + [(float(k), float(v)) for k, v in row.items()]) for a, row in raw.items()
        }
    return _FGRID


def f_rule(average, floor):
    """Slope from the rule."""
    alpha, eps = 1.0 - average, average - floor
    if eps <= 1e-12:
        return 0.0
    kappa = eps / alpha
    grid = _load_fgrid()
    alphas = sorted(grid)
    if not (alphas[0] - 1e-12 <= alpha <= alphas[-1] + 1e-12):
        raise ValueError(
            f'no slope rule for average {average}: the rule covers averages {1 - alphas[-1]:.2f} to {1 - alphas[0]:.2f}'
        )
    for a in alphas:  # a grid point: its tabulated value
        if abs(a - alpha) < _GRID_TOL:
            for k, v in grid[a]:
                if abs(k - kappa) < _GRID_TOL:
                    return float(min(v, f_cap(alpha)))

    def along(a):
        ks, fs = zip(*grid[a])
        return float(np.interp(min(kappa, ks[-1]), ks, fs))

    hi = next(a for a in alphas if a >= alpha - 1e-12)
    lo = max(a for a in alphas if a <= alpha + 1e-12)
    if hi == lo:
        f = along(lo)
    else:
        w = (np.log(alpha) - np.log(lo)) / (np.log(hi) - np.log(lo))
        f = (1 - w) * along(lo) + w * along(hi)
    return float(min(f, f_cap(alpha)))


def get_config(average, floor):
    if abs(average - DEFAULT_AVERAGE) < _TOL and abs(floor - DEFAULT_FLOOR) < _TOL:
        return Config(DEFAULT_AVERAGE, DEFAULT_FLOOR, DEFAULT_SLOPE, 'default')
    return Config(float(average), float(floor), f_rule(average, floor), 'rule')
