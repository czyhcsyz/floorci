"""floorci: per-task intervals with a coverage floor and a batch-average target, for evaluations that pair a
small human-labelled sample with judge scores on every item."""

from .api import Result, ZeroOneLabelWarning, intervals
from .checks import UntestedRangeWarning
from .tables import MissingTablesError, TableCheckError

__version__ = '0.1.0'
__all__ = [
    'MissingTablesError',
    'Result',
    'TableCheckError',
    'UntestedRangeWarning',
    'ZeroOneLabelWarning',
    'intervals',
]
