"""The cells an `ImputeTransformer` filled, as its flag columns mark them, for whatever reads a frame after it.

`ImputeTransformer(flag=True)` writes the flags of the series it fills into `x` to `x_imputed`, whatever its `suffix` (a series
written to `price_filled` has `price_filled_imputed`), so the flag of any column is found from the column's name alone.

A filled value stands in for one that isn't there. As an input that is what the transformer is for. As a target it is not an
actual, wherever it lies: `without_filled` gives the frame a run reads, with those cells of the target missing again.
"""

import re
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd

FLAG_SUFFIX = "_imputed"
_SHIFT = re.compile(r"^(?P<base>.+)(?P<shift>_d[+-]\d+)$")


def is_imputed_flag(column: str) -> bool:
    """Whether a column is named as an `ImputeTransformer(flag=True)` flag, `x_imputed`, or one shifted with its column,
    `x_imputed_d+1`."""
    if column.endswith(FLAG_SUFFIX):
        return True
    shifted = _SHIFT.match(column)
    return shifted is not None and shifted["base"].endswith(FLAG_SUFFIX)


def _holds_flags(frame: pd.DataFrame, name: str) -> bool:
    """Whether the column `name` can be a flag: numbers from 0 to 1 (a flag averaged by a resampling lies between) or booleans,
    without a flag of its own. `ImputeTransformer(suffix="_imputed")` writes a filled series to `x_imputed`, which is none."""
    if f"{name}{FLAG_SUFFIX}" in frame.columns:
        return False
    values = frame[name]
    if isinstance(values, pd.DataFrame) or not pd.api.types.is_numeric_dtype(values):  # booleans count as numeric
        return False
    marks = values.to_numpy(dtype=np.float64, na_value=np.nan)
    return bool(np.all(np.isnan(marks) | ((marks >= 0) & (marks <= 1))))


def imputed_flag(frame: pd.DataFrame, column: Any) -> Optional[str]:
    """The column flagging `column`'s imputed cells: `{column}_imputed`, or for a shifted column `x_d+1` the flag shifted with
    it, `x_imputed_d+1`; None if the frame has neither."""
    names = [f"{column}{FLAG_SUFFIX}"]
    shifted = _SHIFT.match(str(column))
    if shifted is not None:
        names.append(f"{shifted['base']}{FLAG_SUFFIX}{shifted['shift']}")
    return next((name for name in names if name in frame.columns and _holds_flags(frame, name)), None)


def filled_cells(frame: pd.DataFrame, column: Any) -> np.ndarray:
    """Which rows of `column` hold a value its flag marks as filled; none without a flag."""
    flag = imputed_flag(frame, column)
    if flag is None:
        return np.zeros(len(frame), dtype=bool)
    marks = frame[flag].to_numpy(dtype=np.float64, na_value=0.0)
    return frame[column].notna().to_numpy() & (np.nan_to_num(marks) != 0)


def filled_tail(frame: pd.DataFrame, column: Any) -> np.ndarray:
    """Which rows of `column` hold a filled value (`filled_cells`) after its last real one, by the rows' instants, whatever
    their order; every filled one if the frame holds no real value. Only a wait for an input asks this (`_live.lacking_cells`):
    a hole with real values after it is one the publisher left, which no wait fills."""
    filled = filled_cells(frame, column)
    if not filled.any():
        return filled
    real = frame[column].notna().to_numpy() & ~filled
    return filled & np.asarray(frame.index > frame.index[real].max()) if real.any() else filled


def without_filled(data: Any, target: Any) -> Any:
    """`data` as a run of `target` reads it: the target's filled values are missing, and no longer flagged. So they are no actual,
    no training target and no input under the target's own name, as if they had not been filled. That holds inside a gap as
    after the last real value: a run on a day inside a gap can't know whether a real value will follow. Other columns stay,
    `price_d-1` made from the filled price among them.

    A dict of frames gives a dict of them. What needs no change is returned itself, not a copy, so a second call gives the
    same object: a run's plan, checks and period frames are told apart by the frame they were made from."""
    if isinstance(data, Mapping):
        taken = {zone: without_filled(frame, target) for zone, frame in data.items()}
        return taken if any(taken[zone] is not frame for zone, frame in data.items()) else data
    # Anything the run refuses (no frame, no such column, no DatetimeIndex, a column twice) is left for its checks to name.
    if not isinstance(data, pd.DataFrame) or not isinstance(data.index, pd.DatetimeIndex) or target not in data.columns:
        return data
    if isinstance(data[target], pd.DataFrame):
        return data
    filled = filled_cells(data, target)
    if not filled.any():
        return data
    flag = imputed_flag(data, target)
    out = data.copy(deep=False)  # its two columns are replaced below, the others shared and never written
    out[target] = data[target].mask(filled)
    out[flag] = data[flag].mask(filled, False if pd.api.types.is_bool_dtype(data[flag]) else 0)
    return out
