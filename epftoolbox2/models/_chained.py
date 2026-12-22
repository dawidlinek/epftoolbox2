"""The checks a column read from another pipeline's stored forecasts (`ForecastSource`) takes down the chain (step 7a).

`BaseModel._check_inputs` calls `check` once per model, after its own checks. It reads the information set's chained columns
(`InformationSet.chained_inputs`, which `with_source_rules` registers) and the predictors of the model that are built from one,
through their shifts, profiles, day aggregates and the row-wise outputs a transformer computes from it (`derived_columns()`:
`InformationSet.chained_of`):

- **Coverage.** The rows the fits read (`TrainingRows`: each planned issue day's span, or with `refit` its anchor's, per horizon
  and window member, from the frame's first date; of the periods whose lists hold the predictor at that horizon, every period
  for a model of day or pooled units) where such a predictor has no value drop out of training silently. A slot the clock
  doesn't have where a day shift lands (`x_d+1` at 02:00 the day before a spring switch), or that the upstream never plans, is
  no hole of the upstream and isn't counted. Any count is one warning per chained column at every level, `none` included, and an
  `InformationSetError` at `raise`; the counts go to the manifest's `chained_inputs[column]["coverage"]`, recorded, not compared.
- **Late upstream.** An upstream whose leaf models listed inputs as late or without a rule, or whose listing doesn't vouch for
  every forecast it stored (`Upstream.unchecked`: level `none`, `raise` with `unknown` other than "raise", resumed under other
  rules or unverified, forecasts outside the test period its manifest checked), makes every use of its column a `late upstream`
  row of the listing at `warn` and a refusal at `raise`: a chain whose first stage read something after its own issue time is
  never an honest chain by accident.

- **Searched upstream.** An upstream model a search chose (`tune.SearchResult.best`) was chosen on data through its search's
  validation end: what the upstream's manifests say of it is returned as `searched`, which a pipeline's run refuses where it
  reaches its test period (`pipelines.model_pipeline.refuse_chained_on_test`) and the manifest records in `nested_search`.

The manifest records each chained column the model reads (`ChainedInput.record()` and its coverage), whose identity a resume
compares (`results.manifest.chained_differences`).
"""

from __future__ import annotations

import datetime
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .._date_utils import shift_calendar_days
from ..information_set import (
    ChainedInput,
    InformationSet,
    InformationSetError,
    Shift,
    TrainingRows,
    _built_from_name,
    _is_hour_aggregate,
    parse_predictor,
)
from ..results.availability import late_upstream_rows
from ..results.store import outside_stacklevel
from ._calendar import skipped_periods
from ._contract import wall_clock

_STEP = {"1h": 60, "15min": 15}


@dataclass
class ChainedCheck:
    """What `check` found: the manifest's `chained_inputs` (None without a chained column), the `late upstream` rows, and which
    of the upstreams' models a search chose."""

    record: Optional[Dict[str, Dict[str, Any]]] = None
    listing: List[Dict[str, Any]] = field(default_factory=list)
    # The upstreams' models a search chose (`searches`), as the manifest's `nested_search` names them: `chained.{column}`, `chained.{column}.{path}` -> where it was chosen.
    searched: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class _Use:
    chained: ChainedInput
    reads: str  # the name that reads the chained column: the predictor's, or for a row-wise output of it its input's
    cells: Set[Tuple[int, int]] = field(default_factory=set)  # (period, horizon)

    @property
    def horizons(self) -> List[int]:
        return sorted({hz for _, hz in self.cells})


def check(
    model_name: str,
    data: pd.DataFrame,
    lists: Dict[Tuple[int, int], Sequence[str]],
    information_set: Optional[InformationSet],
    availability: str,
    issue_days: Optional[Sequence[datetime.date]],
    rows: Optional[TrainingRows],
    freq: str = "1h",
    every_period: bool = False,
    kept: Optional[Dict[int, np.ndarray]] = None,
) -> ChainedCheck:
    """Coverage and late-upstream checks of the chained predictors in `lists` ((period, horizon) -> names a model reads) on the
    frame `data` at `freq`, for a run issued on `issue_days` (None: no coverage can be told) whose fits read `rows`, of the periods
    whose lists hold a predictor, or of every period (`every_period`: a model of day or pooled units, whose fit reads them all).
    `kept` (horizon -> a mask of the frame's rows) leaves out of the coverage the rows a model drops at that horizon whatever
    the upstream holds (a `ShapeModel`'s rows whose target date isn't native); None counts every row its fits read."""
    if information_set is not None:
        information_set.refuse_rules_on_archive_columns()  # a rule added after `with_source_rules` would be ignored
    if information_set is None or not information_set.chained_inputs():
        return ChainedCheck()
    information_set.refuse_rules_on_chained_columns()  # a rule added after `with_source_rules` would be ignored
    uses: Dict[str, _Use] = {}
    # Each name once, however many lists hold it: its upstream and the name that reads the upstream's column.
    resolved: Dict[str, Tuple[Optional[ChainedInput], str]] = {}
    for (period, hz), names in lists.items():
        for name in names:
            if name not in resolved:
                resolved[name] = information_set._chained_read(name)
            chained, reads = resolved[name]
            if chained is not None:
                uses.setdefault(name, _Use(chained, reads)).cells.add((int(period), int(hz)))
    if not uses:
        return ChainedCheck()

    record: Dict[str, Dict[str, Any]] = {}
    for use in uses.values():
        record.setdefault(use.chained.column, {**use.chained.record(), "coverage": {}})
    holes: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}  # column -> (name, its coverage) of each name with a hole
    if issue_days and rows is not None and len(data.index):
        dates = _row_dates(data.index)
        periods = None if every_period else _row_periods(data.index, freq)
        for name, use in sorted(uses.items()):
            found = coverage(data, name, use, dates, periods, issue_days, rows, kept)
            record[use.chained.column]["coverage"][name] = found
            if found["uncovered"]:
                holes.setdefault(use.chained.column, []).append((name, found))
    chained_of = {use.chained.column: use.chained for use in uses.values()}
    problems = [_coverage_message(model_name, chained_of[column], found) for column, found in sorted(holes.items())]
    for message in problems:
        if availability != "raise":
            warnings.warn(message, UserWarning, stacklevel=outside_stacklevel())

    late = {name: use for name, use in uses.items() if use.chained.late_upstream}
    listing: List[Dict[str, Any]] = []
    if late and availability == "raise":
        problems += [_late_message(model_name, name, use.chained) for name, use in sorted(late.items())]
    elif late and availability == "warn":
        listing = late_upstream_rows(
            (name, period, hz, _rule_of(information_set, name), _late_note(use.chained))
            for name, use in late.items()
            for period, hz in sorted(use.cells)
        )
    if problems and availability == "raise":
        raise InformationSetError("\n".join(problems))
    return ChainedCheck(record, listing, searches(information_set, uses))


def searches(information_set: Optional[InformationSet], names: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """The upstreams' models a search chose behind these names (`ChainedInput.searched`), as the manifest's `nested_search`
    names them. A model reads more than its lists: a sequence model's series, a per-row target's columns."""
    if information_set is None or not information_set.chained_inputs():
        return {}
    found = {chained.column: chained for chained in map(information_set.chained_of, names) if chained is not None}
    return {
        f"chained.{column}" + (f".{path}" if path else ""): dict(search)
        for column, chained in sorted(found.items())
        for path, search in chained.searched.items()
    }


def coverage(
    data: pd.DataFrame,
    name: str,
    use: _Use,
    dates: np.ndarray,
    periods: Optional[np.ndarray],
    issue_days: Sequence[datetime.date],
    rows: TrainingRows,
    kept: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    """How many rows the fits read (at each horizon, on the dates `read_dates` gives, of the periods whose lists hold `name`
    there, every period with `periods` None) hold no value of `name`, less those that can't hold one whatever the upstream does
    (`_off_the_clock`): {"read", "uncovered", "let_off", "first", "last", "run_from", "run_to"} (dates ISO, None with nothing
    uncovered). `let_off` counts the rows without a value that were left out so; `run_from` and `run_to` are the upstream issue
    days whose forecasts the first and last uncovered rows read. A row-wise output of the chained column (`use.reads` names its
    input) is counted by its input where the frame holds it, as another input's gap is no hole of the upstream."""
    if use.reads in data.columns:
        name = use.reads
    values = data[name].to_numpy(dtype=np.float64) if name in data.columns else np.full(len(data.index), np.nan)
    on = np.zeros(len(dates), dtype=bool)
    for hz in use.horizons:
        at = np.isin(dates, read_dates(rows, issue_days, [hz]))
        if periods is not None:
            at &= np.isin(periods, sorted({period for period, h in use.cells if h == hz}))
        if kept is not None and hz in kept:
            at &= kept[hz]  # rows the model drops at this horizon whatever the upstream holds
        on |= at
    hole = on & np.isnan(values)
    off = _off_the_clock(data.index[hole], use.reads, use.chained)
    hole[hole] = ~off
    uncovered = np.flatnonzero(hole)
    out: Dict[str, Any] = {"read": int(on.sum()), "uncovered": int(len(uncovered)), "let_off": int(off.sum())}
    out.update(first=None, last=None, run_from=None, run_to=None)
    if len(uncovered):
        first, last = int(dates[uncovered].min()), int(dates[uncovered].max())
        back = day_shift(use.reads, use.chained.column) - use.chained.horizon
        out["first"] = datetime.date.fromordinal(first).isoformat()
        out["last"] = datetime.date.fromordinal(last).isoformat()
        out["run_from"] = datetime.date.fromordinal(first + back).isoformat()
        out["run_to"] = datetime.date.fromordinal(last + back).isoformat()
    return out


def read_dates(rows: TrainingRows, issue_days: Sequence[datetime.date], horizons: Iterable[int]) -> np.ndarray:
    """The local dates (ordinals) of the rows the fits of these issue days read at these horizons: each fit's
    `training_span`, from its anchor with `refit`, of each window member, never before the frame's first date."""
    days = pd.DatetimeIndex(pd.to_datetime([day.isoformat() for day in issue_days]))
    ordinals = np.array([day.toordinal() for day in issue_days], dtype=np.int64)
    floor = None if rows.first_day is None else datetime.date.fromisoformat(rows.first_day).toordinal()
    intervals: List[Tuple[int, int]] = []
    for window, rule in rows.members or ((rows.window, rows.refit),):
        anchors = np.unique(ordinals - rows.lags(days, rule))
        for hz in horizons:
            span = rows.predictor_days(int(hz), 0, window)  # relative to the fit's own day, its anchor
            intervals.extend((int(a) + span.start, int(a) + span.stop) for a in anchors)
    if not intervals:
        return np.empty(0, dtype=np.int64)
    merged: List[List[int]] = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    out = np.concatenate([np.arange(start, stop, dtype=np.int64) for start, stop in merged])
    return out if floor is None else out[out >= floor]


def day_shift(name: str, column: str) -> int:
    """The days from a row's date to the date of the chained `column` value `name` holds on it: 1 for `x_d+1`, -1 for
    `x_h05_d-1` and `x_day_max_d-1`, the sum of every shift on the way from the name to the column, hours as whole days down."""
    minutes = 0.0
    current = name
    while True:
        chain = parse_predictor(current)
        for candidate, shifts in chain:
            if candidate == column:
                return math.floor((minutes + sum(shift.minutes for shift in shifts)) / 1440.0)
        base, shifts = chain[-1]
        minutes += sum(shift.minutes for shift in shifts)
        built = _built_from_name(base)
        if built is None:
            return math.floor(minutes / 1440.0)
        current = built


_EPOCH_ORDINAL = datetime.date(1970, 1, 1).toordinal()


def _row_periods(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Each row's period: its wall-clock slot of the day (0 on a daily frame, whose rows are one period)."""
    if freq not in _STEP:
        return np.zeros(len(index), dtype=np.int64)
    local = wall_clock(index)
    return np.asarray((local.hour * 60 + local.minute) // _STEP[freq], dtype=np.int64)


def _row_dates(index: pd.DatetimeIndex) -> np.ndarray:
    """Each row's local date as an ordinal."""
    days = wall_clock(index).to_numpy().astype("datetime64[D]").astype(np.int64)
    return days + _EPOCH_ORDINAL


def _off_the_clock(index: pd.DatetimeIndex, name: str, chained: ChainedInput) -> np.ndarray:
    """Which of these rows can't hold a value of `name` whatever the upstream holds, for shifts of the chained column by days
    and by elapsed time (`x`, `x_d+1`, `x_d-1`, `x_d+1_h-1`): the row reads a wall time its frame's clock skips (`x_d+1` at
    02:00 the day before a spring switch, `x_d+1_h-1` at 03:00 then), or a slot the upstream never plans, one its clock skips
    on the issue day it would be issued on (the forecast for 02:00 of the day after a switch at horizon 1); of a day statistic
    (`ForecastSource(agg=)`), every row of a date with such a slot. The shifts are read from the last of the name, applied to
    the row first, as `LagTransformer` builds them: `_h-1` an hour of elapsed time back, `_d+1` the same wall time a local day
    later. An hour aggregate of the chained column (`x_hour_mean_d-1`) is judged one level down: the column it was built from,
    read at the same row through the shifts after it (`x_d-1`), as an hour is whole only with each of its slots, which are the
    row's own hour. A profile (another slot's value), a day aggregate (every slot of its date), a rolling statistic (every day of
    its window), which the row's own slot doesn't decide, and every other name are judged as they stand: no row is let off."""
    out = np.zeros(len(index), dtype=bool)
    if not len(index) or getattr(index, "tz", None) is None:
        return out
    shifts = next((shifts for candidate, shifts in parse_predictor(name) if candidate == chained.column), None)
    if shifts is None:
        base, outer = parse_predictor(name)[-1]
        if not _is_hour_aggregate(base):
            return out
        return _off_the_clock(index, _built_from_name(base) + "".join(_suffix(shift) for shift in outer), chained)
    if any(shift.unit != "d" and shift.unit not in _ELAPSED for shift in shifts):
        return out
    read = _read_at(index, shifts)
    out |= np.asarray(read.isna())
    if chained.freq not in _STEP:  # a daily upstream's stamp is on every date's clock
        return out
    upstream = pd.DatetimeIndex(read[~read.isna()]).tz_convert(chained.data_timezone).tz_localize(None)
    periods = np.asarray((upstream.hour * 60 + upstream.minute) // _STEP[chained.freq], dtype=np.int64)
    issued = upstream.normalize() - pd.Timedelta(days=chained.horizon)
    unplanned = np.zeros(len(upstream), dtype=bool)
    for day in issued.unique():
        gaps = skipped_periods(day.date(), chained.freq, chained.data_timezone)
        if gaps:
            at = np.asarray(issued == day)
            # A day statistic (`ForecastSource(agg=)`) of a date with an unplanned slot is NaN on every row of it: the date is
            # never whole.
            unplanned[at] = True if chained.agg is not None else np.isin(periods[at], list(gaps))
    out[~np.asarray(read.isna())] = unplanned
    return out


# The units of an elapsed-time shift (`LagTransformer`'s names) and pandas' word for them.
_ELAPSED = {"h": "hours", "min": "minutes", "s": "seconds"}


def _read_at(index: pd.DatetimeIndex, shifts: Sequence[Shift]) -> pd.DatetimeIndex:
    """The instant each row reads through `shifts` (in the name's order, so the last is applied to the row first): consecutive
    day shifts at once, by local calendar days (`shift_calendar_days`, NaT where the wall time doesn't exist), elapsed ones by
    adding their time; NaT stays NaT. Day shifts alone are one `shift_calendar_days` of their sum, as they always were."""
    read, days = index, 0
    for shift in reversed(list(shifts)):
        if shift.unit == "d":
            days += shift.offset
            continue
        read = _calendar_days(read, days) + pd.Timedelta(**{_ELAPSED[shift.unit]: shift.offset})
        days = 0
    return _calendar_days(read, days)


def _calendar_days(read: pd.DatetimeIndex, days: int) -> pd.DatetimeIndex:
    """`shift_calendar_days` of the instants of `read` that aren't NaT, NaT elsewhere; `read` itself for no day."""
    if not days:
        return read
    valid = ~np.asarray(read.isna())
    if valid.all():
        return shift_calendar_days(read, days)
    out = pd.Series(pd.NaT, index=range(len(read)), dtype=read.dtype)
    out[valid] = shift_calendar_days(pd.DatetimeIndex(read[valid]), days)
    return pd.DatetimeIndex(out)


def _suffix(shift: Shift) -> str:
    """A shift as its name writes it: `_d-1`, `_h+2`."""
    return f"_{shift.unit}{'+' if shift.offset > 0 else '-'}{abs(shift.offset)}"


def _rule_of(information_set: InformationSet, name: str) -> str:
    rule = information_set.resolve(name).rule
    return "" if rule is None else rule.describe()


def _coverage_message(model_name: str, chained: ChainedInput, found: List[Tuple[str, Dict[str, Any]]]) -> str:
    """One message for the predictors of one chained column with rows their fits read and can't use, and the upstream issue
    days that would cover them."""
    each = "; ".join(
        f"{name} on {one['uncovered']} of {one['read']} rows, from {one['first']} to {one['last']}"
        for name, one in found
    )
    first = min(one["run_from"] for _, one in found)
    last = max(one["run_to"] for _, one in found)
    return (
        f"{model_name}: rows its fits read have no value of {chained.column}: {each}. Those rows drop out of training. "
        f"{chained.column} holds the forecasts of {chained.model} (horizon {chained.horizon}) in {chained.path}; run "
        f"{chained.model} so that it covers the issue days {first} to {last}."
    )


def _late_note(chained: ChainedInput) -> str:
    parts = []
    if chained.late:
        shown = ", ".join(chained.late[:5]) + (f" and {len(chained.late) - 5} more" if len(chained.late) > 5 else "")
        parts.append(f"{chained.model} read inputs after its issue time or without a rule: {shown}")
    if chained.unchecked:
        parts.append(f"nothing vouches for every forecast of {'; '.join(chained.unchecked)}")
    return "; ".join(parts)


def _late_message(model_name: str, name: str, chained: ChainedInput) -> str:
    return (
        f"{model_name}: {name} is a forecast of {chained.model} in {chained.path}, whose own inputs are not known to be out at "
        f"its issue time ({_late_note(chained)}). Run the upstream at availability='raise' without them, or list it with "
        "availability='warn'."
    )
