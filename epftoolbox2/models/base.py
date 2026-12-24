from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Dict,
    Callable,
    Iterable,
    Mapping,
    NamedTuple,
    Protocol,
    Sequence,
    Union,
    Tuple,
    Optional,
)

import contextlib
import contextvars
import datetime
import gc
import inspect
import os
import sys
import warnings

import numpy as np
import pandas as pd

from .._progress import run_progress
from ..scalers.standard import StandardScaler
from ..scalers.registry import ScalerSpec, scaler_spec
from ..results.store import ResultStore, StoreWriter, open_store, outside_stacklevel
from ..results.ref import ModelResultRef, split_by_window, warn_off_the_clock
from ..results.availability import LISTING_TIMES, history_rows, listing_rows, sort_rows, warn_about
from ..results.matching import training_day_rows, warn_about_thin
from ..results.manifest import (
    PAST_THE_FRAME,
    TRAINING_CUT_BY_DATE,
    ManifestMismatchError,
    PlannedForecast,
    FrameHashes,
    build_manifest,
    check_and_write,
    check_stored_lists,
    manifest_path,
    read_windows,
    record_pool_start,
    record_skips,
    settle_versions,
    warn_about_versions,
)
from ..results.windows import TEST, RunWindows, mask_key
from ..results.vintages import vintage_rows
from ..logging import get_logger
from . import _contract
from ._calendar import (
    EXPANDING,
    FREQ_STEPS,
    IssueCalendar,
    MASK_FIRST_DAY,
    MASK_FIT,
    NewestTargets,
    REFIT_AUTO,
    REFIT_EPOCH,
    REFIT_ONCE,
    anchors_of_rules,
    block_days,
    block_rule,
    check_binary_mask,
    check_issue_days_in,
    check_newest_target,
    check_refit,
    check_refit_from,
    every_horizon,
    listed_days,
    mask_members,
    member_rules,
    member_window,
    periods_per_day,
    refit_anchor,
    refit_anchors,
    resolve_horizons,
    resolve_issue_days,
    resolve_training_window,
    rule_name,
    training_span,
)
from .context import (
    TRAIN_ON_MATCHING,
    PredictorPlan,
    _Cells,
    build_plan,
    list_hash,
    mask_digest,
    takes_ctx,
    warn_never_published_in,
)
from ._worker import (
    pool_start,
    torch_settings,
    NOT_PLANNED,
    SKIP_MISSING_TEST_ROW,
    SKIP_NOT_PUBLISHED,
    _pool_init,
    _run_block,
    _run_day,
    block_calls,
    issue_row,
    matching_digest,
    matching_rows,
    non_finite_tasks,
    pool_native_threads,
    skip_record,
    training_row_days,
    training_rows,
)
from .._imputed import without_filled
from .._date_utils import is_utc_index, resolve_date, resolve_span, shift_calendar_days, zone_name
from ..information_set import (
    _STEP_MINUTES,
    DATA_ZONE,
    InformationSetError,
    TrainingRows,
    _built_from_name,
    check_level,
    frame_first_day,
    native_lengths,
    parse_predictor,
    rolling_days,
    rule_dict,
)
from ._cards import ModelCard, Problem, card_problems, run_provenance, require_extras
from ._history import history_batches, history_spec_of, reads_history
from . import _chained, _row_target
from ._units import (
    DAY,
    PERIOD,
    POOLED,
    UNIT_METHODS,
    check_day_level,
    check_lists_by_period,
    check_plan_for_units,
    check_unit_settings,
    unit_kind,
    units_config,
    without_feature,
)
from ._checks import CheckGate  # step 8f: checks before export

if TYPE_CHECKING:  # pragma: no cover
    from ..information_set import InformationSet
    from ..results.checks import ForecastChecks

logger = get_logger(__name__)

# Periods of an ordinary day: one model per period. "1D" has one, a row per local date at one time of day.
_FREQ_TO_PERIODS: Dict[str, int] = {freq: periods_per_day(freq) for freq in FREQ_STEPS}

# A model's own fit, and the two methods a refit forecasts from: `_can_refit` requires them to agree.
_REFIT_METHODS = ("_fit_predict", "_fit_model", "_predict_fitted")
# And the fit from shared statistics an engine group makes (`models/_engine.py`): `_engine_capable` requires all four to agree.
_ENGINE_METHODS = (*_REFIT_METHODS, "_fit_stats")
# What an engine group does in a model's place: a model whose class overrides any of them runs on its own (`_engine_capable`).
_ENGINE_REPLACES = ("run", "_execute", "_run_tasks", "_build_hour_arrays")
# What reads a model's period frames: a chunk reads them once for models that read them as BaseModel does (`_frame_readers`).
_FRAME_READERS = ("_load_periods", "_preprocess", "_shift_index_by_calendar_days", "_compute_period_index")

# ProcessPoolExecutor refuses more workers than this on Windows.
_WINDOWS_MAX_WORKERS = 61

# How many quiet blocks (`quiet_shortfall`) the current thread or task is in: a run there reports no shortfall of forecasts, as
# `verify`'s runs on a cut frame skip its later days by design. A depth, not a flag, so blocks may end in any order; per context,
# so another thread's runs still report theirs.
_QUIET_SHORTFALL: contextvars.ContextVar[int] = contextvars.ContextVar("epftoolbox2_quiet_shortfall", default=0)


@contextlib.contextmanager
def quiet_shortfall():
    """Runs inside report no planned forecasts not produced (`BaseModel._report_counts`); one that produces nothing still
    raises. For `verify`'s runs on a cut frame (`information_set.target_day_cut`), and only in this thread or task."""
    _QUIET_SHORTFALL.set(_QUIET_SHORTFALL.get() + 1)
    try:
        yield
    finally:
        _QUIET_SHORTFALL.set(_QUIET_SHORTFALL.get() - 1)


# How many blocks (`empty_runs_kept`) the current thread or task is in: a run there that produces no forecast keeps its skip
# records and warns, instead of raising. For `ModelPipeline.forecast()`'s run of one issue day, where a member without any
# forecast (every input missing) is what a fallback ladder moves past, never a failed call.
_EMPTY_KEPT: contextvars.ContextVar[int] = contextvars.ContextVar("epftoolbox2_empty_kept", default=0)


@contextlib.contextmanager
def empty_runs_kept():
    """Runs inside keep a run that produced no forecast (its skip records are written and counted) and warn, where
    `BaseModel._report_counts` raises otherwise. Only in this thread or task."""
    _EMPTY_KEPT.set(_EMPTY_KEPT.get() + 1)
    try:
        yield
    finally:
        _EMPTY_KEPT.set(_EMPTY_KEPT.get() - 1)


# Whether the models of one run share what they would each compute alike: the frame contract of each (freq, read days,
# target, horizon) once per `ModelPipeline.run` (`_RunChecks`), and on one set of period frames each column's binary-mask
# verdict per (period, training rows) and the test days' missing rows (`_Periods.memo`). The same computations, kept: False
# computes each again for every model, as before, which the tests compare to the bit.
_SHARED = True
# The `_Periods.memo` key of the (window, newest-target rule, column) whose binary-mask verdicts more than one model of an engine
# chunk reads (`_engine.mask_readers`): only those are kept. Frames without it (a model alone) keep none.
_MASK_READERS = ("mask readers",)


def today_zone(information_set: Optional["InformationSet"], index: Any) -> Optional[str]:
    """The zone whose date `forecast_only`'s "today" is: the issue zone of `information_set` (with `issue_timezone="data"`,
    that of a frame with this index), so that a run after midnight on a host in another zone issues for the market's day.
    None without an information set, or with "data" and an index that has no market's zone: "today" is then the host's
    date, as it always was. The zone is a name that reads back (`in_data_zone`'s, an IANA key for a dateutil zone too)."""
    if information_set is None:
        return None
    if information_set.issue_timezone != DATA_ZONE:
        return information_set.issue_timezone
    try:
        return information_set.in_data_zone(index).issue_timezone
    except ValueError:  # a naive index, UTC or a fixed offset: no market's clock
        return None


def _test_days(test_start: str, test_end: str) -> List[datetime.date]:
    first, last = datetime.date.fromisoformat(test_start), datetime.date.fromisoformat(test_end)
    return [first + datetime.timedelta(days=d) for d in range((last - first).days + 1)]


def _oldest_read(name: str, at: datetime.datetime, zone: Any = None) -> datetime.datetime:
    """The oldest wall-clock time a predictor needs a row of, for its value on the row at `at`, by its name. Its last suffix moves
    the row first and every step counts: `wind_d+1_d-7` is the row 7 days back, whose lead gives no day back. Then come the
    window of a rolling statistic and what the column it was built from needs (`price_d-7_h05` 7 days, `price_d-7_roll7mean_d-1`
    14). An hour, minute or second lag is elapsed time, on `zone`'s clock if given: 24 hours before the midnight after a 23-hour
    day is 23:00 of the day before that one."""
    base, shifts = parse_predictor(name)[-1]
    oldest = at
    for shift in reversed(shifts):
        step = datetime.timedelta(minutes=shift.minutes)
        if shift.unit == "d" or zone is None:
            at += step
        else:
            row = pd.Timestamp(at).tz_localize(zone, ambiguous=True, nonexistent="shift_forward")
            at = (row + step).tz_localize(None).to_pydatetime()
        oldest = min(oldest, at)
    at -= datetime.timedelta(days=rolling_days(base) - 1)
    built_from = _built_from_name(base)
    return min(oldest, at if built_from is None else _oldest_read(built_from, at, zone))


def _days_back(names: Iterable[str], row: int = 730_000, zone: Any = None) -> Tuple[int, Optional[str]]:
    """How many dates before its row's the oldest value of these predictors is, by their names (`_oldest_read`: `price_h05_d-6` 6,
    `load_h-1` an hour before midnight, so 1; `price_roll7mean_d-1` the 7 days ending the day before, so 7), and that predictor;
    (0, None) if none looks back. A frame built from its first date has no such value on its first days, so a row there has a
    missing predictor and doesn't train. Of ordinary days, whatever `row`, or on `zone`'s clock before the date `row` (an
    ordinal)."""
    deepest, which = 0, None
    for name in dict.fromkeys(names):
        try:
            days = row - _oldest_read(name, datetime.datetime.fromordinal(row), zone).toordinal()
        except (OverflowError, ValueError):  # before the calendar's year 1: a name that ends in a date (`x_d-20240101`)
            days = row - 1
        if days > deepest:
            deepest, which = days, name
    return deepest, which


class _FrameHead:
    """From which local date on a frame has its rows whole, and a predictor that looks back has its values.

    `first` is the date of its first row and `whole` the first with a row of its earliest period, the day after where the frame
    starts later in the day (at 01:00, say, a UTC midnight in Warsaw): the fits of the periods before have no row on `first`. A
    date that starts late on its zone's clock (01:00 where a spring switch skips midnight) is whole from there.
    """

    def __init__(self, data: pd.DataFrame, freq: str):
        self._data = data
        self._wall = _contract.wall_clock(data.index)
        self._periods = _contract.period_index(data.index, freq)
        self._found: Dict[str, int] = {}
        self.at = self._wall.min()
        self.first = self.at.date()
        self.whole = datetime.date.fromordinal(self._from(int(np.argmin(data.index.asi8))))

    def _from(self, row: int) -> int:
        """The first date (its ordinal) every period of which comes at or after this row."""
        at, zone = self._wall[row], self._data.index.tz
        late = self._periods[row] > self._periods.min()
        if late and zone is not None:
            late = at > at.normalize().tz_localize(zone, ambiguous=True, nonexistent="shift_forward").tz_localize(None)
        return at.toordinal() + int(late)

    def holds_from(self, names: Iterable[str]) -> int:
        """The first date, as an ordinal, from which every period's row has the values of all these predictors: `whole`, or later
        where one that looks back starts empty. A lag built from the frame itself is empty for as long as it looks back, one
        built before the frame was cut isn't, or for less. A column empty for longer than that is short of its own data, which
        an earlier frame wouldn't give, so no more than `_days_back` is counted, and a day more for an elapsed lag across a 23-hour
        day, where midnight's row reads one date further back."""
        whole = self.whole.toordinal()
        latest = whole
        for name in dict.fromkeys(names):
            if name not in self._found:
                back = _days_back([name])[0]
                if back:
                    back += _days_back([name], whole + back, self._data.index.tz)[0] > back
                self._found[name] = whole + back
                if back and name in self._data.columns:
                    there = np.flatnonzero(pd.notna(self._data[name].to_numpy()))
                    if len(there):
                        earliest = self._from(int(there[np.argmin(self._data.index.asi8[there])]))
                        self._found[name] = min(whole + back, max(whole, earliest))
            latest = max(latest, self._found[name])
        return latest


class _FirstRow(NamedTuple):
    """The earliest row the fits of one training window, (period, horizon) and predictor list train on (`_check_reaches_back`)."""

    row: int  # its date, as an ordinal
    issued: datetime.date  # the issue day of a forecast whose fit trains on it
    horizon: int
    width: int
    rule: Optional[str]
    names: Tuple[str, ...]


def _without_repeats(rows: List[Dict], more: List[Dict]) -> List[Dict]:
    """`rows` with each row of `more` they don't hold already, equal in every field but the list's hash (a column judged both
    in a predictor function's plan, by list, and as a per-row target's), in listing order (`sort_rows`)."""

    def plain(row: Dict) -> Dict:
        return {key: value for key, value in row.items() if key != "list"}

    held = [plain(row) for row in rows]
    return sort_rows([*rows, *(row for row in more if plain(row) not in held)])


def hour_arrays_of(
    hour_data: Dict[int, pd.DataFrame],
    hour_days: Dict[int, np.ndarray],
    target: str,
    horizon: int,
    columns: Sequence[str],
    periods: int,
) -> Dict[int, Dict]:
    """The period arrays a worker's tasks read (`_worker.TaskInputs.hour_arrays`), from period frames (`_load_periods`): per
    period `x` (these columns as float64), `y` (the targets of horizons 1 to `horizon`), `days`, `timestamps` (UTC instants) and
    `col_index`. A fit reads its own columns by name, so arrays of more columns (an engine group's union) give its records
    unchanged."""
    target_cols = _contract.target_columns(target, horizon)
    feature_cols = list(columns)
    hour_arrays = {}
    for hour in range(periods):
        hour_df = hour_data[hour]
        instants = hour_df.index.tz_convert(None) if hour_df.index.tz is not None else hour_df.index  # UTC values
        hour_arrays[hour] = {
            "x": hour_df[feature_cols].to_numpy(dtype=np.float64, copy=True),
            "y": hour_df[target_cols].to_numpy(dtype=np.float64, copy=True),
            "days": hour_days[hour].copy(),
            "timestamps": instants.to_numpy().copy(),
            "col_index": {c: i for i, c in enumerate(feature_cols)},
        }
    return hour_arrays


def _usable_cpu_count() -> int:
    """CPUs this process may run on: a SLURM or taskset allocation, not the whole machine."""
    if hasattr(os, "process_cpu_count"):  # Python 3.13+
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def count_from_env(name: str) -> Optional[int]:
    """The whole number of at least 1 the environment variable `name` holds (`MAX_PROCESSES`, `THREADS_PER_PROCESS`), None when it
    is unset or empty."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        count = int(raw)
    except ValueError:
        count = 0
    if count < 1:
        raise ValueError(
            f"The environment variable {name} must be a whole number of at least 1, got {raw!r} (a Workflow sets it from "
            f"environment.{name.lower()}, `epf run` from its flags). Unset it for the default."
        )
    return count


class _Sink(Protocol):
    """Where a run's records go as its jobs come back (`BaseModel._collect`): a `ResultStore`, or `_MemorySink`."""

    def save(self, record: Dict) -> Any: ...

    def save_skip(self, record: Dict) -> Any: ...


class _MemorySink:
    """The sink of a run without a store: its forecasts, appended to `records` in the order they come. It keeps no skip
    record (none is built without a store: `_RunState.skip_record` is None)."""

    def __init__(self, records: List[Dict]):
        self.records = records

    def save(self, record: Dict) -> None:
        self.records.append(record)

    def save_skip(self, record: Dict) -> bool:
        return False


def _frozen(value: Any) -> Any:
    """`value` as nested tuples, compared by `==` to the bit: dicts by their items in key order, lists and tuples, arrays by
    their type, shape and bytes, sets in order; anything else as it is (callables and classes by identity)."""
    if isinstance(value, dict):
        return (
            "dict",
            tuple((repr(key), _frozen(item)) for key, item in sorted(value.items(), key=lambda kv: repr(kv[0]))),
        )
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_frozen(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(repr(item) for item in value)))
    if isinstance(value, np.ndarray):
        return ("ndarray", value.dtype.str, value.shape, value.tobytes())
    return value


class _Checked(NamedTuple):
    """What `BaseModel._check_inputs` found for one model's inputs (the expanded lists, the columns they read, what
    `availability="warn"` lists for the run and for each window) and the run it checked them for (`run_of`), which
    `run(checked=...)` uses in place of checking again when its own run is that one, of the same model in the same settings:
    `ModelPipeline` checks every model before any runs (`_checked_inputs`)."""

    expanded: Dict[Tuple[int, int], List[str]]
    used_predictors: Tuple[str, ...]
    listing: List[Dict]
    window_listings: Dict[str, List[Dict]]
    run: Tuple[Tuple[Any, ...], Tuple[Any, ...]]
    chained: Optional[Dict[str, Dict]] = None  # the manifest's `chained_inputs` (`models._chained`)
    searched: Optional[Dict[str, Dict]] = None  # the upstreams' models a search chose (`_chained.searches`)

    @staticmethod
    def run_of(
        model: "BaseModel",
        data: pd.DataFrame,
        target: str,
        horizon: int,
        horizons: Optional[Sequence[int]],
        freq: str,
        information_set: Optional["InformationSet"],
        test_start: Optional[str],
        test_end: Optional[str],
        plan: Optional[PredictorPlan],
        availability: str,
        windows: Optional[RunWindows],
        cut_rules: Optional["InformationSet"],
        weekdays: Optional[Sequence[int]],
    ) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        """(the objects a check read, compared by identity: the model, the frame, the information set, the plan, `cut_rules`;
        the model's settings (`BaseModel._check_settings`) and everything else it was given, compared by value), `horizons` as
        the check reads them. So another model's check, or this model's from before a setting changed, is no check of the run."""
        horizons = tuple(range(1, horizon + 1)) if horizons is None else tuple(horizons)
        days = None if weekdays is None else tuple(weekdays)
        return (model, data, information_set, plan, cut_rules), (
            model._check_settings(),
            target,
            horizon,
            horizons,
            freq,
            test_start,
            test_end,
            availability,
            windows,
            days,
        )

    def is_for(self, run: Tuple[Tuple[Any, ...], Tuple[Any, ...]]) -> bool:
        """Whether this check was of `run` (`run_of`): the same objects and equal values."""
        objects, values = run
        return (
            len(objects) == len(self.run[0])
            and all(mine is theirs for mine, theirs in zip(self.run[0], objects))
            and self.run[1] == values
        )


class _Periods(NamedTuple):
    """A frame read into the frames of its periods (`BaseModel._load_periods`), which `_prepare_run(periods=...)` takes from a
    caller that read it once for several models: of one frame (`source`), target, largest horizon and freq, in `columns`, the
    union of theirs (a fit reads its own by name, so the others' change nothing; `_use_periods`)."""

    source: pd.DataFrame
    target: str
    horizon: int
    freq: str
    columns: Tuple[str, ...]
    data: pd.DataFrame  # `_preprocess`ed: targets, day ids and periods
    first_ordinal: int
    hour_data: Dict[int, pd.DataFrame]
    hour_days: Dict[int, np.ndarray]
    # What every model reading these frames computes alike, computed once for all of them (`BaseModel._column_verdicts`,
    # `_missing_test_rows`): a function of the frames and of its key alone.
    memo: Dict[tuple, Any]


class _RunChecks:
    """What the checks of one `ModelPipeline.run` find alike for its models, found once: the frame contract (`check_index`, the
    day-lag time zone, the reserved names) of each (freq, read days, target, largest horizon) its models' checks ask for
    (`BaseModel._check_frame`), which reads the whole index. Of one frame and that call alone, as `FrameHashes`: a frame changed
    in place before the next call is checked again. A check that raises is kept as nothing, so each model reaching it raises."""

    def __init__(self, data: pd.DataFrame):
        self.data = data
        self._passed: set = set()

    def once(self, data: pd.DataFrame, key: tuple, check: Callable[[], None]) -> None:
        """`check()`, unless one under `key` passed on this frame already."""
        if not _SHARED or data is not self.data:
            check()
        elif key not in self._passed:
            check()
            self._passed.add(key)


@dataclass
class _RunState:
    """One model's run between `BaseModel._prepare_run` and `_finish_run`: what `_execute`'s pool and the records need, and the
    counts the skips add to as they come (`skip`). `tasks` are the pending tasks no skip was decided for before any fit."""

    data: pd.DataFrame
    target: str
    horizon: int
    horizons: Tuple[int, ...]
    freq: str
    test_start: str
    test_end: str
    first_day: datetime.date
    weekdays: Optional[Tuple[int, ...]]
    windows: Optional[RunWindows]
    stored_windows: Optional[RunWindows]
    plan: Optional[PredictorPlan]
    expanded: Dict[Tuple[int, int], List[str]]
    listing: List[Dict]
    window_listings: Dict[str, List[Dict]]
    vintages: Any
    matching_lists: Optional[Dict[str, int]]
    calendar: IssueCalendar
    all_tasks: List[tuple]
    pending: List[tuple]
    run_days: List[int]
    n_days: int
    test_days: Dict[int, datetime.date]
    window_days: Optional[Dict[int, Tuple[str, int, int]]]
    run_positions: Optional[Dict[int, tuple]]
    masks: Dict
    store: Optional[ResultStore]
    manifest: Any
    in_memory: Optional[List[Dict]]
    skipped: Counter
    window_skipped: Dict[str, Counter]
    skip_examples: Dict[str, str]
    skip_record: Optional[Callable[[tuple, str], Dict]]
    tasks: List[tuple] = field(default_factory=list)
    # `_worker.POOL_SPAWN_FOR_CUDA` when the run's pool spawned because CUDA was initialised in this process (`pool_start`).
    pool_note: Optional[str] = None
    # Step 8f: the run's checks before export (`run(checks=...)`), which `_collect` passes every job through; None without them.
    check_gate: Optional[CheckGate] = None
    # Where each fit's weights go (`run(save_weights=True)`, `models.saved_fits`), None when the run saves none.
    weights_dir: Optional[str] = None

    def skip(self, task: tuple, outcome: str, example: str, sink: Optional[_Sink], overrule: bool = False) -> None:
        """Count a task with no forecast under its reason (`outcome` before any ": detail"), in its window too, keep `example` if
        it is the reason's first, and write its skip record through `sink` (none without a store). `overrule` writes it over the
        key's forecast on file, one revision above it (`check_failed`)."""
        reason = outcome.partition(": ")[0]
        self.skipped[reason] += 1
        if self.window_days is not None:
            self.window_skipped[self.window_days[task[2]][0]][reason] += 1
        self.skip_examples.setdefault(reason, example)
        if self.skip_record is not None and sink is not None:
            if overrule:
                sink.overrule(self.skip_record(task, outcome))
            else:
                sink.save_skip(self.skip_record(task, outcome))

    def save(self, records: List[Dict], sink: _Sink) -> None:
        """Write forecast records through `sink`; one whose prediction is no finite number (NaN or an infinity) is no forecast,
        counted and written as a `non_finite_forecast` skip record in its place (`_worker.non_finite_tasks`), so `produced`,
        `forecast_counts()` and every comparison on common keys see it, and a resume retries it."""
        kept, non_finite = non_finite_tasks(records, self.first_day)
        for record in kept:
            sink.save(record)
        for (hour, hz, day), outcome in non_finite:
            where = f"period {hour}, horizon {hz}, run date {self.first_day + datetime.timedelta(days=day)}"
            self.skip((hour, hz, day), outcome, f"{where}: {outcome.partition(': ')[2]}", sink)

    def close(self) -> None:
        """Let go of the store, and with it the results file's lock."""
        if self.store:
            self.store.close()


def _predicts_blocks(model: "BaseModel") -> bool:
    """Whether a model whose class defines `_predict_block` predicts each refit unit's block in one call (`_worker.block_calls`:
    with `refit`, `block_predict` True and `_predict_block` defined where `_predict_fitted` is), or a day or pooled model has
    `refit` (`models._units`: such a unit always predicts its block in one call). What `verify` reads as `_predicts_together`
    (`BaseModel.__init_subclass__`)."""
    if model._unit_kind != PERIOD:
        return model.refit is not None
    return block_calls(model)


def _block_co_batch_items(model: "BaseModel", run_day: Any) -> List[datetime.date]:
    """The other issue days of `run_day`'s block, whose rows the call that predicts `run_day`'s forecasts holds whatever the
    run has (`_worker._fit_unit`), in date order: the block of the coarsest member's rule (`_refit_block`), which holds every
    member's under `"auto"`. Empty without a block call (`refit=None`, `block_predict=False`). `verify`'s co-batch check reads
    it as `_co_batch_items` (`BaseModel.__init_subclass__`)."""
    if not _predicts_blocks(model):
        return []
    day = pd.Timestamp(run_day).date()
    return [other for other in block_days(day, model._refit_block) if other != day]


class BaseModel(ABC):
    # Parameters a saved pipeline writes only when not at these values (`ModelPipeline._serialize_component`), so files saved
    # before they existed don't move. A subclass adds its own.
    _WRITTEN_WHEN_SET: Dict[str, Any] = {
        "newest_target": "d-1",
        "refit": None,
        "binary_mask": None,
        "normalise_by": None,
        "bounds": None,
        "zero_when": None,
        "refit_from": None,
    }
    # True for a model that fits nothing and forecasts a column's value on the issue row (`NaiveModel`): its tasks read that row
    # alone (`_worker._row_value`), with no training rows, scaler or fit.
    _fits_nothing: bool = False
    # Why the fits of this model may train on fewer days than its window says, set on the base of a `ResidualModel` given
    # `warmup=`; None for every other model (`_why_short_fits`).
    _short_fits_accepted: Optional[str] = None
    # Set on the model of a search's trial (`tune.bayes`), whose score is compared with other windows': a frame too short for it on
    # any day of the validation period is refused, one its rung leaves out too, whatever its settings accept.
    _searched: bool = False
    # The card of a family whose fit needs an extra or weights (`models._cards.ModelCard`: licence, corpus, runtime packages,
    # weights): the pre-flight checks it before any model of a run fits, and the manifest and `report.provenance()` record it.
    # None for every core model, whose manifests don't change. A class with sizes lists each one's in `_card_variants`.
    _card: Optional[ModelCard] = None
    # False on a family the engine must never take, whatever methods it defines: `_engine_capable` reads it first.
    _engine_ok: bool = True
    # What one fit on the refit calendar holds (`models._units`): `"period"`, every core model's, one period's rows and target;
    # `"day"`, local dates as rows and the P periods of the target day as outputs (`_fit_days`, `_predict_days`); `"pooled"`, the
    # (date, period) rows of every period and one output (`_fit_model`, `_predict_block`). Day and pooled units need `refit`.
    _unit_kind: str = PERIOD
    # True for a family with trained weights to write (`TorchModel`): `run(save_weights=True)` writes each of its fits
    # next to its results (`models.saved_fits`). Any other model refuses `save_weights=True`.
    _saves_weights: bool = False

    @property
    def card(self) -> Optional[ModelCard]:
        """The model's card (read only): licence, corpus, runtime packages and weights; None for a core model."""
        return self._card

    def _preflight(self, seen: Optional[Dict] = None) -> List[Problem]:
        """What this model lacks to run, checked before any model of a run fits (`models._cards.preflight`, which raises one
        error naming every problem of every model): its card's extra, the runtime packages within the card's pins, and its
        weights, resolved from the cache or its `weights` path and hashed. Empty for a model without a card. `seen` keeps what
        one pre-flight found for the models before this one (an extra, a version, a weights file)."""
        return card_problems(self, seen) if self._card is not None else []

    def _runtime_fields(self) -> Dict[str, Any]:
        """The settings of a carded family that change its numbers, recorded in the manifest's `runtime` next to the card's
        package versions and compared on resume: device type, dtype, `tf32`, `threads_per_fit`, `stack`, `pad_to`, as the
        family has them. Empty here; a core model has no `runtime` at all."""
        return {}

    # A class may define `_predict_block(fitted, rows) -> (predictions, coefficients per row)`: from the fit of a refit unit
    # (`_fit_model`), the forecasts of the standardised rows `rows` (n, columns) in one call, a prediction in target units of the
    # scaler and a coefficient list for each row, in their order. Then `_worker._fit_unit` hands it the issue rows of every day
    # of the unit's block that the frame has with finite inputs, not only the run's, padded to the rule's nominal length
    # (`_calendar.nominal_block_length`) with copies of the first, and takes each forecast from its own row, so a call has one
    # shape and holds the same rows alone, in the full block, after a resume and whatever `test_start`. An in-context model
    # (TabPFN) pays for its context once per call, not once per row. Each row's prediction must not depend on the other rows of
    # its call; `verify`'s co-batch check runs the probe over them. Such a class gets `block_predict = True` (False predicts
    # one row at a time through `_predict_fitted`, as every other model), `_predicts_together` and `_co_batch_items(run_day)`
    # (the other days of its block) unless it defines them (`__init_subclass__`). The model in the parent decides
    # (`_worker.block_calls`, handed to the workers in `config["block_predict"]` and recorded in the manifest's `model_params`),
    # and only where `_predict_block` is defined in the class that defines `_predict_fitted`: a subclass with another estimator
    # that inherits `_predict_block` predicts one row at a time. BaseModel defines none of them, and no core model has one.

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        blocks = getattr(cls, "_predict_block", None) is not None
        # A day or pooled unit predicts its block in one call too: the same hooks, without `block_predict` for a day class.
        if not blocks and getattr(cls, "_unit_kind", PERIOD) == PERIOD:
            return
        hooks = [("_predicts_together", property(_predicts_blocks)), ("_co_batch_items", _block_co_batch_items)]
        for name, default in ([("block_predict", True)] if blocks else []) + hooks:
            if not hasattr(cls, name):
                setattr(cls, name, default)

    def __init__(
        self,
        predictors: Union[List[Union[str, Callable]], Callable],
        training_window: Union[int, str, List[Union[int, str]]] = 365,
        name: str = "Model",
        scaler: ScalerSpec = "standard",
        newest_target: str = "d-1",
        refit: Optional[str] = None,
        binary_mask: Optional[str] = None,
        normalise_by: Optional[str] = None,
        bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
        zero_when: Optional[str] = None,
        refit_from: Union[str, datetime.date, None] = None,
    ):
        """`newest_target` is the newest target a forecast issued on D trains on: `"d-1"` the target of D-1, whatever the
        information set says, and `"published"` every target its rule says is known by the issue time on D, per period
        (`InformationSet.newest_targets`), which needs an information set with a rule for the target. A row dated D or later
        never trains. See the docs page Time and Calendars.

        `refit` is how often a model is fitted: None fits every forecast on its own, `"kD"` once every k days and `"kMS"` on the
        first of every k-th month, on a calendar counted from Monday 1970-01-05 (`_calendar.refit_anchor`). A forecast issued on
        D then uses the fit of its anchor a, the refit day on or before D: rows cut as for a forecast issued on a, with the
        newest target as of a's issue time, so nothing after a trains, and each forecast predicted on its own from that fit. Only
        a model with `_fit_model` and `_predict_fitted` (OLS, LassoCV, Ridge, LEAR) can. `"auto"` gives each training window its
        own rule (`_calendar.member_rules`): `"1D"` up to 84 days, `"7D"` for a longer one or `"expanding"`.

        `refit_from` (a local date, `"YYYY-MM-DD"` or a `datetime.date`; it needs `refit`) counts the refit calendar from that date
        instead of the epoch: `"7D"` refits on its weekday, `"kMS"` (from the first of a month) every k months from it, before
        and after it alike. `refit="once"` needs it: one fit on `refit_from`, trained as a forecast issued on it would be (rows up
        to the day before it, or the newest targets `"published"` calls known by its issue time), serves every forecast issued
        on that date or later, and a forecast issued before it raises (there is no fit made by then). A forecast still depends on
        its issue day and the configuration alone.

        `training_window` is how many days of rows a forecast trains on (`_calendar.training_span`), `"expanding"` every row from
        the frame's first local date, or a list of them, such as `[56, 84, 728, "expanding"]`: each member is fitted on its own
        rows, with its own scaler and binary-column mask, exactly as a model with that window alone, and the forecast is their
        mean in target units, made only when every member's is. A list is sorted (ints ascending, then `"expanding"`), and `[W]`
        is `W` in everything (`_calendar.resolve_training_window`).

        `binary_mask` says which training rows decide that a column is binary 0/1, which the scaler leaves as it is: None (the
        default) and `"fit"` read it from the rows of each fit's own span, before any filter, as a refit unit does, so no
        forecast depends on `test_start`. `"first_day"`, the default up to 2.3, reads it without `refit` on the first calendar
        day of the test (or of each window of a run with validation; a predictor function's list on its first planned issue
        day) and keeps it for every forecast of the window, so a forecast can depend on where the test starts; it raises with
        `refit`. Results written with first-day masks refuse to resume under the default: pass `binary_mask="first_day"` to
        resume them. See the docs page Time and Calendars.

        `normalise_by`, `bounds` and `zero_when` are a per-row target (`models._row_target`, the docs page Common Parameters):
        `normalise_by="<column>"` divides each training row's target by that row's value of the column and multiplies the forecast
        by the issue row's (a missing or non-positive value drops a training row; on the issue row a missing one skips the
        forecast as `missing_test_predictors`, one not positive as `non_positive_scale`); `bounds=(low, high)` clips the
        forecast after it is scaled back, in multiples of the scale with `normalise_by` and in target units without, either
        side None for none; `zero_when="<column>"` makes a forecast 0 with no fit where the issue row's 0/1 value is 1, leaving
        the training rows as they are. `{horizon}` may stand in either name. The columns are inputs the model reads (checked by
        the information set, `zero_when`'s on the issue row alone, hashed, perturbed by `verify`), not regressors; a model with
        any of them set runs on the model path, never in an engine group. Periods and pooled units take them; day units, models
        that read history and models that fit nothing (bar `bounds`) refuse them, and `ResidualModel` and `PooledModel` don't
        support them. All None, the default, changes nothing."""
        # A function of `ctx` is planned per forecast (epftoolbox2.models.context); a `(horizon)` or `(horizon, hour)`
        # function gives one list per (period, horizon).
        self._ctx_fn: Optional[Callable] = predictors if callable(predictors) and takes_ctx(predictors) else None
        if self._ctx_fn is not None:
            self._predictors_fn = None
            self.predictors = []
        elif callable(predictors):
            self._predictors_fn = predictors
            self.predictors = []
        else:
            self._predictors_fn = None
            self.predictors = predictors
        self.training_window = training_window
        self.name = name
        self.scaler = scaler  # validated and normalised in __setattr__
        self.newest_target = newest_target  # validated in __setattr__
        self.refit = refit  # validated in __setattr__
        self.binary_mask = binary_mask  # validated in __setattr__, with refit
        self.normalise_by = normalise_by  # validated in __setattr__, as the two below
        self.bounds = bounds
        self.zero_when = zero_when
        # Validated in __setattr__, and with refit when a run resolves the rules (`_refit_rules`).
        self.refit_from = refit_from

        self._data: Optional[pd.DataFrame] = None
        self._hour_data: Dict[int, pd.DataFrame] = {}
        self._hour_days: Dict[int, np.ndarray] = {}
        self._first_day_masks: Dict[
            tuple, Tuple[np.ndarray, np.ndarray]
        ] = {}  # `_scalable_mask`'s, of one run's frames
        self._memo: Dict[tuple, Any] = {}  # `_Periods.memo` of the run's frames
        self._offset: int = 0
        self._last_day: int = 0  # the day id of the run's last calendar day, where a mask's re-read stops
        self._first_ordinal: int = 0  # the date of day id 0
        self._target: str = ""
        self._freq: str = "1h"
        self._periods_per_day: int = 24
        self._used_predictors: List[str] = []
        self._availability_listing: List[Dict] = []
        self._window_listings: Dict[str, List[Dict]] = {}
        # The chained columns the last input check found (`models._chained`), for the manifest; None without any.
        self._chained_record: Optional[Dict[str, Dict]] = None
        # Which of their upstreams' models a search chose, for the manifest's `nested_search`; None without any.
        self._chained_searches: Optional[Dict[str, Dict]] = None
        # A run's newest targets with newest_target="published", by issue day and period; None otherwise.
        self._newest: Optional[NewestTargets] = None

    def __setattr__(self, key, value):
        # The scaler is kept as a name or {"name", "params"} dict, also when assigned after construction, so a
        # typo fails here rather than in every worker and a scaler instance can't be dropped by save().
        if key == "scaler":
            value = scaler_spec(value)
        elif key == "training_window":
            # The normalised form stays the attribute, what YAML and the manifest write; the members are what a run fits.
            value, members = resolve_training_window(value)
            super().__setattr__("_members", members)
        elif key == "newest_target":
            value = check_newest_target(value)
        elif key in ("normalise_by", "zero_when"):
            value = _row_target.check_column(key, value)
        elif key == "bounds":
            value = _row_target.check_bounds(value)
        elif key == "binary_mask":
            value = check_binary_mask(value, getattr(self, "refit", None))
        elif key == "refit_from":
            value = check_refit_from(value)
        elif key == "refit":
            value = check_refit(value)
            check_binary_mask(getattr(self, "binary_mask", None), value)  # whichever of the two is set second raises
            kind = PERIOD if value is None else unit_kind(self)
            if kind != PERIOD and not self._can_refit(kind):
                methods = UNIT_METHODS[kind]
                owners = {name: getattr(self._owner_or_none(name), "__name__", None) for name in methods}
                raise ValueError(
                    f"{type(self).__name__} fits {kind} units, from {' and '.join(methods)}, which one class other than "
                    f"BaseModel must define, and they are {owners}: a subclass that overrides one of them must override all "
                    "of them"
                )
            if value is not None and kind == PERIOD and not self._can_refit():
                owners = {name: self._owner_of(name).__name__ for name in _REFIT_METHODS}
                raise ValueError(
                    f"{type(self).__name__} can't refit on a calendar (refit={value!r}): its `_fit_predict` is "
                    f"{owners['_fit_predict']}'s, and refit forecasts from `_fit_model` and `_predict_fitted`, which are "
                    f"{owners['_fit_model']}'s and {owners['_predict_fitted']}'s, so refit=None and refit would fit different "
                    "models. One class must define all three; a subclass that overrides any of them takes refit only if it "
                    "overrides all three, else leave refit=None."
                )
        super().__setattr__(key, value)

    @classmethod
    def _owner_of(cls, name: str) -> type:
        """The class of the model's method resolution order that defines `name`."""
        return next(klass for klass in cls.__mro__ if name in vars(klass))

    @classmethod
    def _owner_or_none(cls, name: str) -> Optional[type]:
        """The class of the method resolution order that defines `name`, None if none does."""
        return next((klass for klass in cls.__mro__ if name in vars(klass)), None)

    @classmethod
    def _can_refit(cls, kind: Optional[str] = None) -> bool:
        """Whether the model fits once and forecasts from the fit (`_fit_model`, `_predict_fitted`), which `refit` needs, and
        that fit is the one `refit=None` makes: one class (not BaseModel) defines all three of `_fit_predict`, `_fit_model` and
        `_predict_fitted`. A subclass of OLSModel that overrides `_fit_predict` alone would be refitted with OLS, and one that
        overrides the other two alone would refit with its own estimator while `refit=None` fits OLS.

        `kind` `"day"` or `"pooled"` asks the same of that unit's methods (`_units.UNIT_METHODS`: `_fit_days` and `_predict_days`,
        or `_fit_model` and `_predict_block`)."""
        if kind is not None and kind != PERIOD:
            owners = {cls._owner_or_none(name) for name in UNIT_METHODS[kind]}
            return len(owners) == 1 and None not in owners and BaseModel not in owners
        owners = {cls._owner_of(name) for name in _REFIT_METHODS}
        return len(owners) == 1 and BaseModel not in owners

    def _engine_capable(self, plan: Optional[PredictorPlan] = None, forecast_only: bool = False) -> bool:
        """Whether `ModelPipeline(engine="on")` runs this model in an engine group (`models/_engine.py`) rather than through its
        own `run`: one class other than BaseModel defines `_fit_predict`, `_fit_model`, `_predict_fitted` and `_fit_stats`
        (`_can_refit`'s rule with the fit from statistics, so a subclass that overrides the fit without `_fit_stats` isn't fitted
        with its parent's estimator), it fits something (not `NaiveModel`), its plan (`plan`, of a predictor function) has no
        `train_on="matching"` list, the run isn't `forecast_only`, and its class keeps BaseModel's `run`, `_execute`,
        `_run_tasks` and `_build_hour_arrays`, which a group does in their place, and the instance sets none of them itself.
        OLS, Ridge, LassoCV and LEAR are. A class with `_engine_ok = False` (every carded family) never is, read first, so a
        `_fit_stats` it gains later can't make it capable by accident; nor is a model of day or pooled units (`_unit_kind`),
        whose fits the engine's statistics of one period's rows don't make, nor one with a per-row target (`normalise_by`,
        `bounds`, `zero_when`), whose targets differ per row from its group's."""
        owners = {
            next((klass for klass in type(self).__mro__ if name in vars(klass)), None) for name in _ENGINE_METHODS
        }
        return (
            self._engine_ok
            and self._unit_kind == PERIOD
            and len(owners) == 1
            and None not in owners
            and BaseModel not in owners
            and all(self._owner_of(name) is BaseModel and name not in vars(self) for name in _ENGINE_REPLACES)
            and not self._fits_nothing
            and not _row_target.is_set(self)
            and not forecast_only
            and not (plan is not None and plan.uses_matching)
        )

    def _frame_readers(self) -> Tuple[Any, ...]:
        """The classes whose `_load_periods`, `_preprocess`, `_shift_index_by_calendar_days` and `_compute_period_index` read
        this model's period frames: an engine chunk reads the frames once for the models whose readers are all BaseModel's
        (`_engine.engine_groups`); a model of a class that reads them otherwise is a group of its own, whose frames it reads
        itself, since such a method can depend on the instance (two instances of one class with different lags). A reader set
        on the instance itself (`model._preprocess = ...`) is the instance's: the model itself in its place."""
        return tuple(self if name in vars(self) else self._owner_of(name) for name in _FRAME_READERS)

    @property
    def _mask_rule(self) -> str:
        """Which rows decide a fit's binary columns: `"fit"` its own (None, the default, and `"fit"`), or `"first_day"` the
        window's first day (by name only). A model that fits nothing scales nothing and keeps `"first_day"`, so its run and its
        manifest stay as they were."""
        if self.binary_mask is None:
            return MASK_FIRST_DAY if self._fits_nothing else MASK_FIT
        return self.binary_mask

    @property
    def _masks_from_fits(self) -> bool:
        """Whether each fit reads its binary-column mask from its own span's rows, in the worker (`_worker._fit_member`, and
        `_fit_unit` for a refit unit), so the parent computes none and no mask depends on a window's first day: with `refit`, or
        the `"fit"` rule (`_mask_rule`, the default)."""
        return self.refit is not None or self._mask_rule == MASK_FIT

    @property
    def _refit_rules(self) -> Tuple[Optional[str], ...]:
        """The refit rule of each training window, in member order (`_calendar.member_rules`): `refit` for each, or with `"auto"`
        each window's own, each counted from `refit_from` when set (`"7D@2024-01-03"`). All None without `refit`; a ValueError
        where `refit` and `refit_from` don't go together (`_calendar.check_refit_pair`)."""
        return member_rules(self._members, self.refit, getattr(self, "refit_from", None))

    @property
    def _refit_block(self) -> Optional[str]:
        """The coarsest of the members' rules (`_calendar.block_rule`): `refit` itself unless it is `"auto"` with windows on both
        sides of 84 days. A pool job is one of its blocks, a record's `refit_anchor` is its anchor, the oldest fit a forecast
        uses, and the rows a run reads go back from it. None without `refit`."""
        return block_rule(self._refit_rules)

    def _anchor_days(self, issue_days: Iterable[Any]) -> List[datetime.date]:
        """Every day a fit of a forecast on these issue days is made on: the anchors of each member's rule, each once, in date
        order (`_calendar.anchors_of_rules`). With one rule, `refit_anchors`."""
        return anchors_of_rules(issue_days, self._refit_rules)

    @property
    def _model_kwargs(self) -> Dict:
        return {}

    # Whether the model fits with scikit-learn (OLS, Ridge, LassoCV): its manifest then records the release (`scikit_learn`,
    # provenance; a resume under another warns). A carded family records its packages in `runtime` instead.
    _uses_scikit_learn: bool = False

    @property
    def _scikit_learn_version(self) -> Optional[str]:
        """The scikit-learn release a model that fits with it runs on (`_uses_scikit_learn`), None for every other model."""
        if not self._uses_scikit_learn or self._card is not None:
            return None
        import importlib.metadata

        try:
            return importlib.metadata.version("scikit-learn")
        except importlib.metadata.PackageNotFoundError:  # pragma: no cover - scikit-learn is a core dependency
            return None

    @property
    def _kernel_backend(self) -> Optional[str]:
        """The backend of the LEAR kernels the model fits with (`models._lars._kernels`), None for one that uses none. A run
        reads it once in the parent, before its pool starts (which also compiles numba's kernels there), and records it with
        the manifest's provenance."""
        return None

    @property
    def _known_only(self) -> bool:
        """Whether a forecast whose input its rule puts after the issue time is no forecast (`not_published`), rather than an
        input the information-set check refuses or lists: a benchmark that is a published forecast (`NaiveModel`)."""
        return False

    def _resolve_day(self, date_str: str, label: str) -> int:
        """The day id of a local date the data has a row on. By date, not by `.loc[date_str]`: on a daily frame stamped at
        midnight pandas reads that as the one row's timestamp rather than its date."""
        day = datetime.date.fromisoformat(date_str).toordinal() - self._first_ordinal
        days = self._data["day"].to_numpy()
        if (days == day).any():
            return int(day)
        first, last = (datetime.date.fromordinal(int(d) + self._first_ordinal) for d in (days.min(), days.max()))
        raise ValueError(_contract.day_not_in_data(label, date_str, first, last))

    def run(
        self,
        data: pd.DataFrame,
        test_start: str = None,
        test_end: str = None,
        target: str = "price",
        horizon: Optional[int] = None,
        freq: str = "1h",
        save_to: str = None,
        forecast_only: bool = False,
        information_set: Optional["InformationSet"] = None,
        allow_manifest_mismatch: bool = False,
        require_manifest: bool = False,
        plan: Optional[PredictorPlan] = None,
        availability: str = "raise",
        warn_listing: bool = True,
        windows: Optional[RunWindows] = None,
        frame_hashes: Optional[FrameHashes] = None,
        cut_rules: Optional["InformationSet"] = None,
        horizons: Optional[Sequence[int]] = None,
        issue_days: Optional[Sequence[str]] = None,
        checked: Optional["_Checked"] = None,
        save_coefficients: bool = True,
        checks: Optional["ForecastChecks"] = None,
        save_weights: bool = False,
    ) -> ModelResultRef:
        """Forecast every period and horizon the clock has on each day in [test_start, test_end] and on its target day.

        A forecast (period, h, D) trains on the rows of its period dated in `training_span` and forecasts from the last row dated
        D: see `epftoolbox2.models._calendar`.

        A target cell an `ImputeTransformer` filled (`{target}_imputed` marks it) is read as missing: it is no actual, no training target and no input named `target` (`epftoolbox2._imputed.without_filled`).

        `horizon=H` forecasts every horizon from 1 to H, 7 if neither it nor `horizons` is given. `horizons` forecasts the ones it
        lists, such as `[1, 3, 7]` or `range(3, 10)`, and nothing else; giving both raises (`resolve_horizons`). Each forecast
        (period, h, D) reads its own rows whatever else is listed, so its record is what a run with `horizon=max(horizons)`
        gives it, and `range(1, H + 1)` is `horizon=H` in everything. Targets are built for 1 to the largest horizon.

        `issue_days` forecasts on the weekdays it names only, such as `["friday"]` (any case; all seven are every day). Training
        is untouched: every date's row trains, and a list's binary-column mask is read from the window's first calendar day as
        in a run of every day, so a Friday's record is that of a run of every day. A day of another weekday is no issue day:
        nothing is planned on it, missing or skipped. A window without one of these weekdays raises.

        With `information_set`, `availability` says what happens to a predictor known after the issue time (see
        epftoolbox2.information_set): "raise", the default here, refuses it before any fit; "warn" goes on and lists it in
        a warning, the returned ref and the manifest; "none" does neither. It doesn't change a forecast (see
        `ModelPipeline`). `ModelPipeline` defaults to "warn" and passes `warn_listing=False`, having warned for all its
        models at once.

        With `save_to`, a manifest is written next to the results (see epftoolbox2.results.manifest) and,
        if one is already there, compared to this run's configuration before anything is resumed. `save_to` names the format:
        `<name>.jsonl`, or `<name>.parquet` for a directory of Parquet parts (`results.store.open_store`); `save_coefficients=False`
        writes `coefficients` as `[]` there. `save_weights=True` (a model with trained weights, `TorchModel`, only)
        writes each fit that trained to `<name>.weights/` next to them (`models.saved_fits`); it changes no forecast,
        record or manifest. `allow_manifest_mismatch` overwrites a disagreeing manifest instead of raising;
        `require_manifest` raises instead of warning when `save_to` has results but no manifest.

        `plan` is what `ModelPipeline` built for a predictor function of `ctx` before any model ran, for this data,
        test period, horizon and freq; without it the run builds its own. A model with fixed lists has none. If a list has
        `train_on="matching"` the plan also holds the list of each day its forecasts can train on, and this run warns before
        any fit about forecasts with no more such days than predictors.

        `windows` (what `ModelPipeline.run(validation=..., test=...)` resolves to, see `epftoolbox2.results.windows`)
        forecasts the days of its windows in place of [test_start, test_end]. The returned ref covers the whole run and its
        `by_window` holds a ref per window. Its records carry `window`, their `day_in_test` counts from the start of it, and
        each window reads its binary-column masks from its own first day, which leaves every forecast what a plain run over
        that window gives. A plain run into results made with windows is treated as a run of the test window alone, so that
        its records and masks are checked and the windows on file stay recorded.

        `frame_hashes` is what `ModelPipeline.run` shares between its models, for this `data`, so that each column of a frame is
        hashed once per call.

        A model with `newest_target="published"` reads its newest training target from the target's rule in `information_set`.
        `cut_rules` is an information set read for that alone, when `information_set` isn't given: nothing is checked or listed
        with it, and a predictor function doesn't answer through it. `leakage_probe` runs models so. A `known_only` model
        (`NaiveModel`) reads from either which of its forecasts are published by the issue time: the others are `not_published`.

        `checked` is what `ModelPipeline` found when it checked this model's inputs before any model ran (`_checked_inputs`): a run
        it was found for uses it instead of checking again, and any other run checks its inputs itself.

        `checks` (`results.checks.ForecastChecks`, what `ModelPipeline(checks=...)` passes) checks each (issue day, horizon) of
        forecasts before any is written: a day failing a check has none, each key a `check_failed` skip record with the failing
        checks in `detail`, counted as a skip (see `models._checks`). The manifest records them, and a resume with others raises
        `ManifestMismatchError`. None, the default, checks nothing.

        The run is `_prepare_run` (windows, the plan, the checks, the period frames, the masks, the store and its manifest, the
        pending tasks and the skips decided before any fit), `_execute` (the pool) and `_finish_run` (counts, the ref).
        """
        state = self._prepare_run(
            data,
            test_start,
            test_end,
            target,
            horizon,
            freq,
            save_to,
            forecast_only,
            information_set,
            allow_manifest_mismatch,
            require_manifest,
            plan,
            availability,
            warn_listing,
            windows,
            frame_hashes,
            cut_rules,
            horizons,
            issue_days,
            checked,
            save_coefficients=save_coefficients,
            checks=checks,
            save_weights=save_weights,
        )
        try:
            self._execute(state)
            return self._finish_run(state)
        finally:
            state.close()

    def _weights_dir(self, save_to: Optional[str], save_weights: bool) -> Optional[str]:
        """Where `run(save_weights=True)` writes this model's fits (`<name>.weights` next to `save_to`), None without
        it; a ValueError for a model whose weights can't be saved or a run without `save_to`, before anything else of
        the run."""
        if not save_weights:
            return None
        self._check_saves_weights()
        if not save_to:
            raise ValueError(
                f"{self.name}: save_weights=True writes each fit next to the model's results: give save_dir (save_to)"
            )
        from .saved_fits import weights_dir_of

        return str(weights_dir_of(save_to))

    def _check_saves_weights(self) -> None:
        """A ValueError for a model `save_weights=True` can't write the fits of: one with no trained weights."""
        if not self._saves_weights:
            raise ValueError(
                f"{self.name}: save_weights=True writes a neural network's trained weights, and "
                f"{type(self).__name__} has none (TorchModel, MLPHourlyModel and MLPDailyModel have)"
            )

    def _warn_about_weights(self, weights_dir: Optional[str], stored: int, any_results: bool) -> None:
        """Warn where the files of `save_weights=True` won't be those of the results beside them, `stored` of this run's
        forecasts on file as it starts (`any_results`: any forecast at all, of other days too): no results, though the
        directory holds fits (an earlier run's, whose results were removed); or some of this run's, though it holds none
        (a run that saved no weights: what is stored isn't fitted again)."""
        if weights_dir is None:
            return
        from .saved_fits import saved_fits

        held = len(saved_fits(weights_dir))
        if held and not any_results:
            warnings.warn(
                f"{self.name}: {weights_dir} holds {held} fits of an earlier run, and {self.name} has no results here. "
                "This run writes over those of its own units and leaves the others, so the folder may mix two "
                "configurations: remove it first to keep this run's fits alone.",
                UserWarning,
                stacklevel=outside_stacklevel(),
            )
        elif stored and not held:
            warnings.warn(
                f"{self.name}: {stored} forecasts are stored already, by a run that saved no weights, and a stored "
                "forecast isn't fitted again: save_weights=True writes the fits of the forecasts still to come only.",
                UserWarning,
                stacklevel=outside_stacklevel(),
            )

    def _prepare_run(
        self,
        data: pd.DataFrame,
        test_start: Optional[str],
        test_end: Optional[str],
        target: str,
        horizon: Optional[int],
        freq: str,
        save_to: Optional[str],
        forecast_only: bool,
        information_set: Optional["InformationSet"],
        allow_manifest_mismatch: bool,
        require_manifest: bool,
        plan: Optional[PredictorPlan],
        availability: str,
        warn_listing: bool,
        windows: Optional[RunWindows],
        frame_hashes: Optional[FrameHashes],
        cut_rules: Optional["InformationSet"],
        horizons: Optional[Sequence[int]],
        issue_days: Optional[Sequence[str]],
        checked: Optional["_Checked"] = None,
        periods: Optional["_Periods"] = None,
        save_coefficients: bool = True,
        writer: Optional[StoreWriter] = None,
        fit_path: Optional[str] = None,
        checks: Optional["ForecastChecks"] = None,
        save_weights: bool = False,
    ) -> "_RunState":
        """Everything of `run` before the pool, for its arguments: the windows, the plan (or its check), the inputs' check
        (`checked` if it was found for this run, else `_check_inputs`), the period frames (`periods` if given: read once by
        `_load_periods` for several models, see `_use_periods`), the masks, the store and its manifest, the pending tasks and
        the skips decided here (`missing_test_row`, `not_published`), whose skip records go to the store at once. The store
        stays open in the state (`_RunState.close`), and is closed here if this raises. `writer` is a `StoreWriter` the store is
        opened on, shared with other models' stores (an engine group, `models/_engine.py`); without it the store writes on its
        own thread. `fit_path` is the manifest's (an engine group's fits from shared statistics; None: the model path).

        Called by `run`: each stacklevel here counts `run`'s frame, so a warning is attributed where it was when `run` was one
        function (to the caller of `run`, mostly)."""
        weights_dir = self._weights_dir(save_to, save_weights)
        self._set_freq(freq)
        check_level(availability)
        data = without_filled(data, target)  # before the plan and the checks, which are of this very frame
        horizon, horizons = resolve_horizons(horizon, horizons, 7)
        weekdays = resolve_issue_days(issue_days)
        information_set, cut_rules = self._rules_for(data, information_set, cut_rules)
        rules = self._cut_rules(information_set, cut_rules)

        if windows is not None:
            test_start, test_end = windows.first_day, windows.last_day
        elif forecast_only:
            zone = today_zone(information_set, data.index)
            test_start, test_end = resolve_span(test_start, test_end, zone)
        else:
            if test_start is None or test_end is None:
                raise ValueError("test_start and test_end are required unless forecast_only=True")
            test_start = resolve_date(test_start)
            test_end = resolve_date(test_end)
        if windows is None and save_to:
            on_file = read_windows(save_to)
            if on_file is not None:
                windows = self._as_run_of_test_window(
                    on_file, test_start, test_end, forecast_only, allow_manifest_mismatch
                )

        self._check_issue_days(test_start, test_end, windows, weekdays)

        self._target = target
        # The newest targets of every calendar day, as a run of every day reads them: a list's mask is read on the window's first
        # day, whatever its weekday, and the reach of the training rows mustn't depend on the weekdays.
        calendar_days = self._days_of(test_start, test_end, windows)
        newest = self._newest_targets(data, target, horizon, freq, rules, calendar_days)
        if plan is None:
            plan = self._plan_predictors(
                data,
                target,
                horizon,
                freq,
                information_set,
                test_start,
                test_end,
                availability=availability,
                windows=windows,
                cut_rules=cut_rules,
                horizons=horizons,
                weekdays=weekdays,
                stacklevel=5,
            )
        else:
            self._check_plan_is_for(
                plan,
                data,
                horizon,
                freq,
                information_set,
                test_start,
                test_end,
                availability,
                windows,
                newest,
                horizons,
                weekdays,
            )
        run = _Checked.run_of(
            self,
            data,
            target,
            horizon,
            horizons,
            freq,
            information_set,
            test_start,
            test_end,
            plan,
            availability,
            windows,
            cut_rules,
            weekdays,
        )
        if checked is not None and checked.is_for(run):
            # Checked by `ModelPipeline` before any model ran, for exactly this run: what the check leaves on the model.
            expanded = checked.expanded
            self._used_predictors = list(checked.used_predictors)
            self._availability_listing = checked.listing
            self._window_listings = checked.window_listings
            self._chained_record = checked.chained
            self._chained_searches = checked.searched
        else:
            expanded = self._check_inputs(
                data,
                target,
                horizon,
                freq,
                information_set,
                test_start,
                test_end,
                plan=plan,
                availability=availability,
                windows=windows,
                cut_rules=cut_rules,
                horizons=horizons,
                weekdays=weekdays,
                stacklevel=5,
            )
        # A direct `run` has had no pre-flight. After the settings and inputs are checked, which need no package, and before
        # anything that does: the manifest's weights and versions, and the pool.
        require_extras(self)
        listing = self._availability_listing
        window_listings = self._window_listings
        if warn_listing:
            warn_about({self.name: listing}, stacklevel=4)
        used_columns = list(dict.fromkeys([target, *self._used_predictors]))
        # What the archive of each input holds, by its rule: recorded, read by nothing that makes a number.
        vintages = vintage_rows(information_set, freq, self._used_predictors, () if plan is None else plan.queried)

        if periods is None:
            self._load_periods(data, used_columns, horizon, target)
        else:
            self._use_periods(periods, data, used_columns, horizon, target)
        self._newest = newest

        first_day = datetime.date.fromisoformat(test_start)
        if windows is None:
            self._offset = self._resolve_day(test_start, "test_start")
            test_end_day = self._last_day = self._resolve_day(test_end, "test_end")
            run_days = [
                day
                for day in range(test_end_day - self._offset + 1)
                if weekdays is None or (first_day + datetime.timedelta(days=day)).weekday() in weekdays
            ]
        else:
            for name, (start, end) in windows.periods:
                self._resolve_day(start, f"{name} start")
                self._resolve_day(end, f"{name} end")
            self._offset = self._resolve_day(test_start, "first day of the run")
            self._last_day = self._offset + (datetime.date.fromisoformat(test_end) - first_day).days
            run_days = [(datetime.date.fromisoformat(day) - first_day).days for day in windows.issue_days(weekdays)]
        n_days = len(run_days)
        test_days = {d: first_day + datetime.timedelta(days=d) for d in run_days}
        # A run of every day calls it as it did before `issue_days`, so a test that stands in for it still binds.
        calendar = (
            IssueCalendar(freq, data.index.tz, horizons)
            if weekdays is None
            else IssueCalendar(freq, data.index.tz, horizons, weekdays)
        )
        absent_slots = {
            (period, (day.date() - first_day).days)
            for period, day in self._missing_test_rows(freq, list(test_days.values()))
        }
        self._data = None

        all_tasks = calendar.tasks(first_day, run_days)

        window_days = None if windows is None else self._window_days(windows, first_day, weekdays)
        # What a worker reads a task's day by: its window, days since the window's start, and place among the issue days, which
        # a plan and the newest targets are indexed by. A plain run of every day has no entry, its place being its day.
        run_positions = window_days
        if windows is None and weekdays is not None:
            run_positions = {day: (None, day, position) for position, day in enumerate(run_days)}
        if self._masks_from_fits:
            # A fit reads its mask from its own rows, in the worker (`_worker._fit_member`, `_fit_unit`): no window or first day
            # decides it.
            masks = {} if windows is None else {name: {} for name, _ in windows.periods}
        elif windows is not None:
            masks = self._window_masks(plan, windows, horizons, first_day)
        elif plan is not None:
            masks = self._plan_scalable_masks(plan)
        else:
            masks = self._precompute_scalable_masks(horizons)
        stored_windows = None
        manifest = None

        kernels = self._kernel_backend  # before any pool forks: numba compiles once, here
        # Held until the run is over, manifest included: a second writer of these results raises (`ResultStore`).
        store = (
            (open_store if writer is None else writer.open)(
                save_to, test_start=test_start, lock=True, save_coefficients=save_coefficients
            )
            if save_to
            else None
        )
        try:
            if store and data.index.tz is not None and zone_name(data.index.tz) is None:
                warnings.warn(
                    f"{self.name}: the data's time zone {data.index.tz!r} has no name that reads back, so a report() from the files in "
                    f"{store.path.parent} won't know which periods a date has on the clock: it plans every period of every day and "
                    "judges a whole day by its records. Give the index a named zone, such as tz_convert('Europe/Warsaw').",
                    UserWarning,
                    stacklevel=3,
                )
            if store:
                frame_hashes = FrameHashes(data) if frame_hashes is None else frame_hashes
                manifest = build_manifest(
                    model=self,
                    data=data,
                    used_columns=used_columns,
                    expanded=expanded,
                    target=target,
                    horizon=horizon,
                    horizons=horizons,
                    freq=freq,
                    test_start=test_start,
                    test_end=test_end,
                    information_set=information_set,
                    predictor_function=None if plan is None else plan.function_record(),
                    predictor_lists=None if plan is None else plan.manifest_lists(masks if windows else {TEST: masks}),
                    availability=self._manifest_availability(information_set, availability, listing, window_listings),
                    windows=windows,
                    binary_masks=self._fixed_mask_digests(plan, windows, masks, horizons),
                    read_columns=() if plan is None else sorted(plan.queried),
                    frame_hashes=frame_hashes,
                    training_cut=self._training_cut(rules, target, freq, test_end),
                    issue_days=weekdays,
                    vintages=vintages,
                    kernels=kernels,
                    fit_path=fit_path,
                    chained_inputs=getattr(self, "_chained_record", None),
                    chained_searches=getattr(self, "_chained_searches", None),
                    scikit_learn=self._scikit_learn_version,
                )
                if checks is not None:  # step 8f: compared on resume, no key without them
                    manifest.checks = checks.to_dict()

                if windows is None:
                    stored_actual = self._lost_actual_lookup(data, target, first_day, test_end, horizon)
                else:
                    stored_actual = self._stored_actual_lookup(first_day)

                def check_stored():
                    check_stored_lists(
                        manifest_path(store.path),
                        manifest,
                        store.iter_lines(
                            cols=[
                                "hour",
                                "horizon",
                                "run_date",
                                "predictor_list",
                                "matching_days",
                                "window",
                                "actual",
                                "refit_anchor",
                            ]
                        ),
                        self._stored_forecast_lookup(plan, masks, windows, weekdays),
                        allow_mismatch=allow_manifest_mismatch,
                        model_name=self.name,
                        stored_actual=stored_actual,
                    )

                if plan is not None and windows is None:
                    check_stored()
                check_and_write(
                    manifest_path(store.path),
                    manifest,
                    has_existing_results=store.has_results(),
                    save_format=store.save_format,
                    save_coefficients=save_coefficients,
                    allow_mismatch=allow_manifest_mismatch,
                    require_manifest=require_manifest,
                    model_name=self.name,
                    frame_hashes=frame_hashes,
                    # A plain run of fixed lists has nothing per record to compare, except a refit's anchors and the actuals
                    # this frame no longer has. One of a predictor function was checked above.
                    check_stored=check_stored
                    if windows is not None or (plan is None and (self.refit is not None or stored_actual is not None))
                    else None,
                )
                if availability != "none" and manifest.availability is not None:
                    listing = manifest.availability["listing"]  # with what earlier runs listed for other test periods
                    window_listings = manifest.availability.get("windows", window_listings)
                vintages = manifest.vintages  # with what earlier runs read for other test periods
                stored_windows = None if manifest.windows is None else RunWindows.from_dict(manifest.windows)
            matching_lists = None
            if plan is not None and plan.uses_matching:
                matching_lists = self._matching_lists(plan)
                absent = {(period, first_day.toordinal() + day) for period, day in absent_slots}
                counts = self._matching_day_counts(plan, target, absent)
                warn_about_thin(
                    training_day_rows(self.name, self._matching_uses(plan, counts), matching_lists), stacklevel=3
                )
            pending = store.get_missing(all_tasks) if store else all_tasks
            if store:
                warn_about_versions(manifest, store.path, self.name, adds=bool(pending))
            self._warn_about_weights(
                weights_dir, len(all_tasks) - len(pending), store is not None and store.has_results()
            )
            unpublished = self._unpublished(data, rules, freq, expanded, plan, test_days, run_days, pending)

            state = _RunState(
                data=data,
                target=target,
                horizon=horizon,
                horizons=horizons,
                freq=freq,
                test_start=test_start,
                test_end=test_end,
                first_day=first_day,
                weekdays=weekdays,
                windows=windows,
                stored_windows=stored_windows,
                plan=plan,
                expanded=expanded,
                listing=listing,
                window_listings=window_listings,
                vintages=vintages,
                matching_lists=matching_lists,
                calendar=calendar,
                all_tasks=all_tasks,
                pending=pending,
                run_days=run_days,
                n_days=n_days,
                test_days=test_days,
                window_days=window_days,
                run_positions=run_positions,
                masks=masks,
                store=store,
                manifest=manifest,
                in_memory=None if save_to else [],
                skipped=Counter(),
                window_skipped={} if windows is None else {name: Counter() for name, _ in windows.periods},
                skip_examples={},
                skip_record=self._skip_records(store, first_day, run_positions, plan, expanded),
                weights_dir=weights_dir,
            )
            if checks is not None:  # step 8f: each job's forecasts through the checks (`_collect`)
                state.check_gate = CheckGate(checks, freq, data.index.tz, first_day)
            for task in pending:
                if (task[0], task[2]) in absent_slots:
                    state.skip(task, SKIP_MISSING_TEST_ROW, f"period {task[0]} on {test_days[task[2]]}", store)
                elif task in unpublished:
                    where = f"period {task[0]}, horizon {task[1]}, run date {test_days[task[2]]}"
                    state.skip(task, SKIP_NOT_PUBLISHED, where, store)
                else:
                    state.tasks.append(task)
            return state
        except BaseException:
            if store:
                store.close()
            raise

    def _execute(self, state: "_RunState", sink: Optional["_Sink"] = None) -> None:
        """Fit and forecast the run's tasks in one pool (`_run_tasks`), each record written through `sink` as its job comes back
        (`_collect`): the run's store, or without one the list `_finish_run` holds in memory. The store is flushed and the period
        frames let go of however it ends."""
        if sink is None:
            sink = state.store if state.store else _MemorySink(state.in_memory)
        try:
            if state.tasks:
                self._run_tasks(state.tasks, state, sink)
        finally:
            if state.store:
                state.store.flush()
            self._cleanup()

    def _finish_run(self, state: "_RunState") -> ModelResultRef:
        """Everything of `run` after the pool: the skip counts into the manifest, the shortfall's warning (or error), and the
        ref of the run, split by window. Not after a crash: what it skipped so far is no count of anything. The store stays open
        (`_RunState.close`). Called by `run`: its stacklevels count `run`'s frame, so its warnings point at the caller of `run`."""
        store = state.store
        windows = state.windows
        plan = state.plan
        # Step 8f: a member-day still held (none when every task came back), checked, and its writes on file.
        if state.check_gate is not None:
            state.check_gate.finish(state, store if store else _MemorySink(state.in_memory))
            if store:
                store.flush()
        if store and state.pool_note:
            record_pool_start(manifest_path(store.path), state.manifest, state.pool_note)
        if store:
            record_skips(
                manifest_path(store.path),
                state.manifest,
                {TEST: state.skipped} if windows is None else state.window_skipped,
            )

        if not state.pending:
            print(f"All {len(state.all_tasks)} tasks completed")
        if store:
            missing = set(store.get_missing(state.all_tasks))
            produced = len(state.all_tasks) - len(missing)
            settle_versions(
                manifest_path(store.path), state.manifest, added=any(task not in missing for task in state.pending)
            )
        else:
            produced = len(state.in_memory)
        self._report_counts(len(state.all_tasks), produced, state.skipped, state.skip_examples)

        ref = ModelResultRef(
            name=self.name,
            path=store.path if store else None,
            count=len(state.all_tasks),
            test_start=state.test_start,
            test_end=state.test_end,
            horizon=state.horizon,
            freq=self._freq,
            _results=state.in_memory,
            produced=produced,
            skipped=dict(state.skipped),
            predictor_lists=None if plan is None else plan.describe(),
            availability_listing=state.listing,
            windows=windows,
            matching_lists=state.matching_lists,
            zone=state.data.index.tz,
            horizons=None if every_horizon(state.horizon, state.horizons) else state.horizons,
            issue_days=state.weekdays,
            vintages=state.vintages,
            provenance=run_provenance(self, state.manifest, windows, state.test_start),
        )
        if store:
            warn_off_the_clock({self.name: ref}, stacklevel=3)
        if windows is not None:
            ref.by_window = split_by_window(
                ref,
                windows,
                state.calendar,
                skipped=state.window_skipped,
                predictor_lists=None if plan is None else self._window_lists(plan, windows),
                listings=state.window_listings,
                target_before=(state.stored_windows or windows).target_before,
            )
            empty = [name for name, part in ref.by_window.items() if part.produced == 0]
            if empty:
                warnings.warn(
                    f"{self.name}: no forecasts in the {' and '.join(empty)} window of this run. See forecast_counts().",
                    UserWarning,
                    stacklevel=3,
                )
        return ref

    @staticmethod
    def _rules_for(
        data: pd.DataFrame, information_set: Optional["InformationSet"], cut_rules: Optional["InformationSet"]
    ) -> Tuple[Optional["InformationSet"], Optional["InformationSet"]]:
        """Both information sets told the periods the values of `data` came from (`InformationSet.with_periods_of`), which
        `ModelPipeline` told them already for its runs: each stays the object it is then."""
        told = None if information_set is None else information_set.with_periods_of(data)
        if cut_rules is None or cut_rules is information_set:
            return told, None if cut_rules is None else told
        return told, cut_rules.with_periods_of(data)

    def _cut_rules(
        self, information_set: Optional["InformationSet"], cut_rules: Optional["InformationSet"]
    ) -> Optional["InformationSet"]:
        """The information set the training cut is read from: `information_set`, or `cut_rules` without one."""
        if information_set is not None and cut_rules is not None and cut_rules is not information_set:
            raise ValueError(f"{self.name}: pass information_set or cut_rules, not both")
        return information_set if information_set is not None else cut_rules

    def _warn_about_step_filled(
        self,
        data: pd.DataFrame,
        target: str,
        freq: str,
        information_set: Optional["InformationSet"],
        cut_rules: Optional["InformationSet"],
        stacklevel: int,
        queried: Iterable[str] = (),
    ) -> None:
        """`_contract.warn_about_step_filled_realised` for the predictors used, the columns a predictor function read (`queried`), a
        sequence model's series, and the target where `newest_target="published"` reads its rule: a realised column spread from
        hours over quarter-hours that the information set wasn't told of."""
        names = [*(self._used_predictors or ()), *sorted(queried)]
        spec = history_spec_of(self, target)
        if spec is not None:
            names += [*spec.past, *spec.known_ahead]
        if self.newest_target == "published":
            names.append(target)
        elif spec is not None:
            names.append(f"{target}_d-1")  # its context ends at D-1, as its training targets do
        _contract.warn_about_step_filled_realised(
            data, freq, names, self._cut_rules(information_set, cut_rules), self.name, stacklevel=stacklevel
        )

    @staticmethod
    def _check_issue_days(
        test_start: str, test_end: str, windows: Optional[RunWindows], weekdays: Optional[Sequence[int]]
    ) -> None:
        """A ValueError if a window of the run (or its test period) has none of the listed weekdays."""
        for name, (start, end) in windows.periods if windows is not None else [("test", (test_start, test_end))]:
            check_issue_days_in(start, end, weekdays, name)

    def _newest_targets(
        self,
        data: pd.DataFrame,
        target: str,
        horizon: int,
        freq: str,
        rules: Optional["InformationSet"],
        issue_days: Optional[Sequence[datetime.date]],
    ) -> Optional[NewestTargets]:
        """The newest target of each forecast on these issue days, for `newest_target="published"`; None for `"d-1"`, which
        reads no information set. Raises without one, or without a rule for the target, whatever the level: the rule decides
        numbers. `issue_days` None only checks that it could be read.

        With `refit` they are read on the anchors of these days instead, as of the issue time on each anchor: a unit's rows are
        cut there, so a target published between the anchor and the issue day doesn't train (`_newest_of` then takes anchors).
        With `"auto"` on the anchors of every member's rule, each once (`_anchor_days`)."""
        if self.newest_target == "d-1":
            return None
        if rules is None:
            raise InformationSetError(
                f"{self.name}: newest_target='published' trains on every target its rule says is known by the issue time, "
                "so it needs an information set: pass information_set (or issue_time) to the ModelPipeline, or "
                "information_set to run()."
            )
        # The window whose targets are checked under a rule over time: the largest a fit reads (`_reach_window`).
        window = self._reach_window(data, issue_days)
        if issue_days is None:
            rules.newest_targets(target, freq, data.index, [], horizon, window)
            return None
        days = list(issue_days) if self.refit is None else self._anchor_days(issue_days)
        return NewestTargets(days, rules.newest_targets(target, freq, data.index, days, horizon, window))

    def _training_cut(
        self, rules: Optional["InformationSet"], target: str, freq: str, test_end: Optional[str] = None
    ) -> Dict[str, Any]:
        """What a manifest's `training_cut` says of this run: rows by date, with an `"expanding"` training window the frame's
        first local date its rows start on (`expanding_from`; read after `_load_periods`), with `refit` the rule and its epoch (and
        with `"auto"` each member's resolved rule, `refit_rules`), with the `"fit"` rule (`_mask_rule`: None, the default, or
        `"fit"`) and no `refit` that rule (`binary_mask`: with `refit` it is the refit's own, and `"first_day"`, the default up to
        2.3, is what results without it were written with, so neither is written), and with
        `newest_target="published"` what the newest target is read from. The information set isn't compared on resume, but these
        decide numbers, and so do the periods up to `test_end` that such columns' values were spread from (`native_periods`)."""
        cut = dict(TRAINING_CUT_BY_DATE)
        if EXPANDING in self._members:
            # Where an expanding window's rows start: the frame's first local date, day id 0 (the data hash covers it too).
            cut["expanding_from"] = datetime.date.fromordinal(self._first_ordinal).isoformat()
        if self.refit is not None:
            # Which fit a forecast uses: its anchor depends on the rule and the epoch (`refit_from` where given), and nothing else.
            cut.update(refit=self.refit, refit_epoch=self.refit_from or REFIT_EPOCH)
            if self.refit == REFIT_AUTO:
                # The rule each member resolved to, in member order: what the code made of "auto", which decides numbers.
                cut["refit_rules"] = [rule_name(rule) for rule in self._refit_rules]
        elif self._mask_rule == MASK_FIT:
            # Which rows decide a fit's binary columns: its own, not the window's first day's.
            cut["binary_mask"] = MASK_FIT
        if self._known_only and rules is not None:
            # Which forecasts exist: the information set isn't compared, but its rules and issue time decide these.
            cut["known_only"] = self._published_by(rules, freq)
        spec = history_spec_of(self, target)
        if spec is not None and rules is not None:
            # Where a sequence model's series are cut (`models._history`): every series' rule, the issue time and its zone decide
            # what each context holds, whatever the newest target.
            cut["history"] = self._history_rules_of(spec, rules, freq)
        periods = {} if rules is None else self._deciding_periods(rules, spec, target, freq, test_end)
        if periods:
            # Written only then, so every other manifest is as it was.
            cut["native_periods"] = periods
        if self.newest_target == "d-1":
            return cut
        rule = rules._resolve_for(target, _STEP_MINUTES[freq]).rule
        return {
            **cut,
            "newest_target": self.newest_target,
            # Without the note and the class, which decide nothing: a list of rules with their periods for a `RuleChain`.
            "target_rule": rule_dict(rule, ("note", "vintage")),
            "issue_time": rules.issue_time,
            "issue_timezone": rules.issue_timezone,
        }

    def _deciding_periods(
        self, rules: "InformationSet", spec: Any, target: str, freq: str, test_end: Optional[str]
    ) -> Dict[str, List[float]]:
        """Column -> the lengths in minutes of the periods longer than a slot that its realised values were spread from
        (`native_lengths`), of the columns whose availability decides the forecasts: a published target, a sequence model's
        series, a `known_only` model's inputs that a longer period can make unknown."""
        step = _STEP_MINUTES[freq]
        names = [target] if self.newest_target == "published" else []
        names += [] if spec is None else list(spec.names)
        if self._known_only:
            names += [
                name for name in self._used_predictors if not _contract.known_whatever_the_period(name, rules, step)
            ]
        found = {name: native_lengths(rules._resolve_for(name, step), step, test_end) for name in dict.fromkeys(names)}
        return {name: lengths for name, lengths in found.items() if lengths}

    @staticmethod
    def _history_rules_of(spec: Any, rules: "InformationSet", freq: str) -> Dict[str, Any]:
        """What decides where a sequence model's series are cut: each series' resolved rule (without the note and the class, which
        decide nothing, as `target_rule`; None for one without a rule, which no run gets past), the issue time and its zone."""
        step = _STEP_MINUTES[freq]
        resolved = {}
        for name in spec.names:
            rule = rules._resolve_for(name, step).rule
            resolved[name] = None if rule is None else rule_dict(rule, ("note", "vintage"))
        return {"rules": resolved, "issue_time": rules.issue_time, "issue_timezone": rules.issue_timezone}

    def _newest_of(self, period: int, day: Any) -> Any:
        """The newest target, relative to each issue day, of these day ids of a run: -1 with `newest_target="d-1"`. With
        `refit` the day ids are anchors (of any member's rule), the only days it was read on."""
        if self._newest is None:
            return -1
        return self._newest.at(period, np.asarray(day, dtype=np.int64) + self._first_ordinal)

    def _published_by(self, rules: "InformationSet", freq: str) -> Dict[str, Any]:
        """What decides which forecasts of a `known_only` model exist: the issue time and each input's resolved rule (without the
        note and the vintage class, which decide nothing, as `target_rule`; None for a column without one, which counts as known)."""
        step = _STEP_MINUTES[freq]
        resolved = {}
        for name in self._used_predictors:
            rule = rules._resolve_for(name, step).rule
            resolved[name] = None if rule is None else rule_dict(rule, ("note", "vintage"))
        return {"issue_time": rules.issue_time, "issue_timezone": rules.issue_timezone, "rules": resolved}

    def _unpublished(
        self,
        data: pd.DataFrame,
        rules: Optional["InformationSet"],
        freq: str,
        expanded: Dict[Tuple[int, int], List[str]],
        plan: Optional[PredictorPlan],
        test_days: Dict[int, datetime.date],
        run_days: Sequence[int],
        tasks: Iterable[Tuple[int, int, int]],
    ) -> set:
        """The tasks of a `known_only` model whose one input its rule puts after the issue time on their issue day: no forecast
        existed yet, so the task is `not_published`, at every availability level. Empty for any other model, or without an
        information set. The cell is read through `_Cells.known`, the path of `ctx.published` and `violations`; a column
        without a rule counts as known, as at the level "warn" (at "raise" the check has already refused it, if `unknown`
        says so)."""
        tasks = list(tasks)
        if not self._known_only or rules is None or not tasks:
            return set()
        position = {day: i for i, day in enumerate(run_days)}
        cells = _Cells(data, rules, freq, [test_days[day] for day in run_days], "warn")
        out = set()
        for period, hz, day in tasks:
            at = position[day]
            names = expanded[(period, hz)] if plan is None else plan.lists[int(plan.assignment[(period, hz)][at])]
            if not cells.known(names[0])[period, at]:
                out.add((period, hz, day))
        return out

    def _issue_time_checks(self, information_set: "InformationSet") -> Tuple[Callable, Callable]:
        """`information_set.check` and `information_set.late_uses`, as this model's fixed lists are judged by them. A cell a
        `known_only` model's rule puts after the issue time is no forecast (`_unpublished`), so it is neither refused nor
        listed; a column without a rule still is, as `unknown` and the level say."""
        if not self._known_only:
            return information_set.check, information_set.late_uses

        def check(expanded, target, freq, index, test_start=None, test_end=None, model_name="Model", **kwargs):
            _, unknown = information_set.violations(expanded, target, freq, index, test_start, test_end, **kwargs)
            information_set._report_unknown(unknown, model_name)
            information_set._log_assumptions(model_name)

        def late_uses(*args, **kwargs):
            return [use for use in information_set.late_uses(*args, **kwargs) if use.column.rule is None]

        return check, late_uses

    def _as_run_of_test_window(
        self, on_file: RunWindows, test_start: str, test_end: str, forecast_only: bool, allow_mismatch: bool
    ) -> RunWindows:
        """A plain run into results made with windows is a run of the test window alone, if that is the window on file: it
        can't say anything about the others, and must not replace it without being asked to."""
        period = (test_start, test_end)
        if not allow_mismatch and (on_file.test not in (None, period) or (forecast_only and on_file.test is None)):
            raise ManifestMismatchError(
                f"{self.name}: these results were made with the windows {on_file.periods}, and a run on {period} with no "
                "validation= would change them. Pass validation= and test= to say what the windows are now, use a "
                "different save_dir, or pass allow_manifest_mismatch=True to resume anyway."
            )
        return RunWindows.fixed(None, period)

    def _stored_actual_lookup(self, first_day: datetime.date) -> Callable[[int, int, str], Any]:
        """What a fresh run's `actual` is for a key: the `y` of the worker's row on the issue day.

        `PAST_THE_FRAME` for an issue day after the frame's last day. The frame's and not the period's: a period's last row can
        come before the last day, as the hour skipped on a spring switch does. NaN for a day with no such row, where a fresh run
        has no forecast to compare: a stored number there is no forecast of this frame, such as an old record of a slot the clock
        doesn't have, built from the day before. None if nothing can be said."""
        columns: Dict[Tuple[int, int], np.ndarray] = {}
        last_day = max((int(days[-1]) for days in self._hour_days.values() if len(days)), default=None)

        def lookup(period: int, horizon: int, run_date: str) -> Any:
            day = self._offset + (datetime.date.fromisoformat(run_date) - first_day).days
            days = self._hour_days.get(period)
            name = f"{self._target}_d+{horizon}"
            if days is None or name not in self._hour_data[period].columns:
                return None
            if last_day is not None and day > last_day:
                return PAST_THE_FRAME
            if len(days) == 0 or day < days[0]:
                return None
            row = issue_row(days, day)
            if row is None:
                return float("nan")
            key = (period, horizon)
            if key not in columns:
                columns[key] = self._hour_data[period][name].to_numpy(dtype=np.float64)
            return float(columns[key][row])

        return lookup

    def _lost_actual_lookup(
        self, data: pd.DataFrame, target: str, first_day: datetime.date, test_end: str, horizon: int
    ) -> Optional[Callable[[int, int, str], Any]]:
        """For the resume of a plain run: NaN for a key whose target cell is in this frame and empty, None for every other key.
        None instead of a lookup if no target cell of the run is empty, so that a complete frame costs no reading of the records.

        A plain run's data hash ends with its last issue day, so nothing else sees that a target after it, which a stored
        `actual` reads, is gone: a price an `ImputeTransformer` filled, stored as an actual before `without_filled` left such
        cells out, or one withdrawn since. A cell that has a value now, or lies past this frame, says nothing."""
        last = datetime.date.fromisoformat(test_end) + datetime.timedelta(days=int(horizon))
        dates = data.index.date
        empty = data[target].isna().to_numpy() & (dates > first_day) & (dates <= last)
        if not empty.any():
            return None
        index = data.index[empty]
        periods = _contract.period_index(index, self._freq).tolist()
        holes = {(period, date.toordinal()) for period, date in zip(periods, index.date)}
        actual_of = self._stored_actual_lookup(first_day)

        def lookup(period: int, horizon: int, run_date: str) -> Any:
            if (period, datetime.date.fromisoformat(run_date).toordinal() + horizon) not in holes:
                return None
            actual = actual_of(period, horizon, run_date)
            return actual if isinstance(actual, float) and np.isnan(actual) else None

        return lookup

    @staticmethod
    def _manifest_availability(
        information_set, availability: str, listing: List[Dict], window_listings: Optional[Dict[str, List[Dict]]] = None
    ) -> Optional[Dict]:
        """What a manifest records about the issue-time check; level "none" adds nothing, as if it had not run."""
        if information_set is None or availability == "none":
            return None
        recorded = {"level": availability, "times": LISTING_TIMES, "listing": listing}
        if window_listings:
            recorded["windows"] = window_listings
        return recorded

    @staticmethod
    def _window_days(
        windows: RunWindows, first_day: datetime.date, weekdays: Optional[Sequence[int]] = None
    ) -> Dict[int, Tuple[str, int, int]]:
        """Each issue day of the run, counted from `first_day` -> (its window, calendar days since the window's start, place
        among the run's issue days). With `weekdays` only the days of those weekdays are issue days."""
        days = {}
        position = 0
        for name, (start, end) in windows.periods:
            first = (datetime.date.fromisoformat(start) - first_day).days
            last = (datetime.date.fromisoformat(end) - first_day).days
            for day in range(first, last + 1):
                if weekdays is not None and (first_day + datetime.timedelta(days=day)).weekday() not in weekdays:
                    continue
                days[day] = (name, day - first, position)
                position += 1
        return days

    def _window_masks(
        self, plan, windows: RunWindows, horizons: Sequence[int], first_day: datetime.date
    ) -> Dict[str, Dict]:
        """Window -> its binary-column masks, as a plain run over that window alone computes them, from its first day and
        no day after its last."""
        masks = {}
        for name, (start, end) in windows.periods:
            offset = self._offset + (datetime.date.fromisoformat(start) - first_day).days
            last = self._offset + (datetime.date.fromisoformat(end) - first_day).days
            if plan is None:
                masks[name] = self._precompute_scalable_masks(horizons, offset, last)
            else:
                masks[name] = self._plan_scalable_masks(plan, plan.days_between(start, end), offset, last)
        return masks

    def _fixed_mask_digests(
        self, plan: Optional[PredictorPlan], windows: Optional[RunWindows], masks: Dict, horizons: Sequence[int]
    ) -> Optional[Dict[str, str]]:
        """The `binary_masks` of a manifest: a fixed list's digests per window in a run with windows, a predictor function's
        none (they stay with each list). A plain run of fixed lists records its digests, under the test window's key, only where
        a column with no value on the first day was read again on a later day and that changed a mask: results scaled before
        that re-read existed have none, and `check_and_write` refuses to resume them (`unrecorded_masks`). Every other plain
        manifest is as it was. A model with `refit` or the "fit" rule has none: a fit's mask is a function of its rows, which
        the data hash covers (and a refit's records carry their anchors)."""
        if plan is not None or self._masks_from_fits:
            return None
        if windows is not None:
            return self._mask_digests(masks)
        unread = self._precompute_scalable_masks(horizons, self._offset, self._offset)
        if all(np.array_equal(mask, unread[key]) for key, mask in masks.items()):
            return None
        return self._mask_digests({TEST: masks})

    @staticmethod
    def _mask_digests(masks: Dict[str, Dict[Tuple, np.ndarray]]) -> Dict[str, str]:
        """Digests by `mask_key`: masks keyed (period, horizon), or (period, horizon, member) for a list of training windows."""
        return {
            mask_key(window, period, horizon, *member): mask_digest(mask)
            for window, window_masks in masks.items()
            for (period, horizon, *member), mask in window_masks.items()
        }

    @staticmethod
    def _window_lists(plan: PredictorPlan, windows: RunWindows) -> Dict[str, List[Dict]]:
        return {name: plan.describe(plan.days_between(start, end)) for name, (start, end) in windows.periods}

    def _run_tasks(self, tasks: List[tuple], state: "_RunState", sink: "_Sink") -> None:
        """Fit and forecast `tasks` of the run `state` in a pool of processes, each initialised once with the model's arrays,
        lists, config and class (`_pool_init`): a job is a day, or with `refit` a block (`_jobs`), and each job's records go
        through `sink` as it comes back (`_collect`)."""
        # Targets for every horizon from 1 to the largest, whatever is planned: the worker reads the column of `hz - 1`.
        hour_arrays = self._build_hour_arrays(max(state.horizons))
        threads_per_process, n_processes = self._executor_config()
        expanded_preds, config = self._worker_inputs(state, threads_per_process)
        jobs = self._jobs(tasks, state.first_day)
        days_with_tasks = len({t[2] for t in tasks})
        n_processes = min(n_processes, len(jobs))  # a worker runs whole days (blocks); more would sit idle
        if sys.platform == "win32":
            n_processes = min(n_processes, _WINDOWS_MAX_WORKERS)
        model_cls, model_kwargs = self._worker_model()

        mp_context, state.pool_note = pool_start(self._workers_need(), (model_cls, model_kwargs))
        if "torch_threads" in config:
            config.update(torch_settings(mp_context))
        with (
            pool_native_threads(mp_context.get_start_method() == "spawn"),  # the workers start no OpenBLAS thread
            ProcessPoolExecutor(
                max_workers=n_processes,
                mp_context=mp_context,
                initializer=_pool_init,
                initargs=(hour_arrays, expanded_preds, config, model_cls, model_kwargs),
            ) as pool,
        ):
            run_job = _run_day if self.refit is None else _run_block
            try:
                futures = {pool.submit(run_job, day_tasks): day for day, day_tasks in jobs.items()}
                with run_progress() as progress:
                    task_id = progress.add_task(
                        f"[cyan]{self.name}",
                        total=state.n_days,
                        completed=state.n_days - days_with_tasks,
                    )
                    for future in as_completed(futures):
                        job = futures.pop(future)  # its records leave with it: the parent holds one job's at a time
                        try:
                            day_results, day_skipped = future.result()
                        except Exception as exc:
                            what = (
                                f"run date {state.first_day + datetime.timedelta(days=job)}"
                                if self.refit is None
                                else f"the refit block from {job}"
                            )
                            raise RuntimeError(f"{self.name}: forecasting failed for {what}: {exc}") from exc
                        self._collect(state, day_results, day_skipped, sink)
                        progress.advance(task_id, len({t[2] for t in jobs[job]}))
            except BaseException:
                # Whatever stops the loop (a task, a failed write the store raises in `_collect`, an interrupt): no job not
                # yet started runs. Results already saved stay in the store, so a fixed rerun resumes from here.
                pool.shutdown(wait=True, cancel_futures=True)
                raise

    def _worker_model(self) -> Tuple[type, Dict]:
        """(the class, its keyword arguments) a worker rebuilds the model that fits the run's tasks from, with `predictors=[]`
        (`_worker.task_inputs`): this model's own. `ResidualModel` gives its learner's."""
        return type(self), self._model_kwargs

    def _worker_inputs(self, state: "_RunState", threads_per_process: int) -> Tuple[Dict, Dict]:
        """(the expanded lists, the config) a worker runs the run's tasks with (`_worker.TaskInputs`, with the period arrays of
        `_build_hour_arrays` and the model rebuilt from its class and `_model_kwargs`): every option of the model a fit reads,
        explicitly, so a worker needs nothing else of the parent's."""
        horizons, plan, masks = state.horizons, state.plan, state.masks
        if plan is None:
            expanded_preds = self._precompute_expanded_predictors(horizons)
            scalable_masks = self._precompute_scalable_masks(horizons) if masks is None else masks
        else:
            expanded_preds = {list_id: list(names) for list_id, names in enumerate(plan.lists)}
            scalable_masks = masks
        config = {
            "offset": self._offset,
            "test_start": state.test_start,
            "training_window": self.training_window,
            "scalable_masks": scalable_masks,
            # A list of training windows: each member fitted on its own rows (`_worker._fit_member`), their forecasts averaged.
            **({"members": self._members} if len(self._members) > 1 else {}),
            # Passed in config rather than _model_kwargs, so subclasses that override _model_kwargs can't drop it.
            "scaler": self.scaler,
            "threads_per_process": threads_per_process,
            "freq": self._freq,
        }
        if block_calls(self):
            # This model's units predict their blocks in one call (`_worker._fit_unit`): decided here, on the model itself, since
            # a worker's model is rebuilt with refit=None from `_model_kwargs`, which may leave `block_predict` out.
            config["block_predict"] = True
        if plan is not None:
            config["task_lists"] = plan.assignment
            config["list_hashes"] = plan.hashes
            if plan.uses_matching:
                config["matching"] = {
                    "lists": plan.day_lists,
                    "start": self._grid_start(plan),
                    "first_ordinal": self._first_ordinal,
                    "ids": plan.matching_ids,
                }
        else:
            # Each record's `list_hash`: the hash a predictor function returning the (period, horizon)'s list gets.
            config["fixed_list_hashes"] = {key: list_hash(names) for key, names in expanded_preds.items()}
        if state.run_positions is not None:
            config["run_days"] = state.run_positions
        if state.weights_dir is not None:
            # Each fit that trains writes its file there (`_worker.fit_save`, `models.saved_fits`): what a worker's fit
            # doesn't know.
            config["weights"] = {
                "dir": state.weights_dir,
                "model": self.name,
                "newest_target": self.newest_target,
                "first_ordinal": self._first_ordinal,
                "freq": self._freq,
                "periods": self._periods_per_day,
                "timezone": zone_name(state.data.index.tz),
                # Issue days with a stored forecast, by horizon: a fit made again for such a block must be the same one.
                "stored_days": {} if state.store is None else state.store.issue_days(),
            }
        if self._fits_nothing:
            config["fits"] = False  # each task reads its issue row alone (`_worker._row_value`)
        units = units_config(self, self._periods_per_day)
        if units is not None:
            # Day or pooled units (`_worker._run_unit`): their kind, the periods of a day and the target transform.
            config["units"] = units
        if self._mask_rule == MASK_FIT and self.refit is None:
            # Each fit reads its mask from its own span's rows (`_worker._fit_member`); `scalable_masks` is empty. A refit unit
            # always does (`_worker._fit_unit`).
            config["binary_mask"] = MASK_FIT
        row_target = _row_target.config_of(self, range(1, max(horizons) + 1))
        if row_target is not None:
            # `normalise_by`'s and `zero_when`'s column of each horizon and `bounds` (`models._row_target`); no key without them.
            config["row_target"] = row_target
        if self.refit is not None:
            # The newest targets were read on the anchors (`_newest_targets`), and a unit looks its own up by date. `rule` is the
            # block's, `rules` each member's (`member_rules`): a unit is anchored on its member's.
            config["refit"] = {
                "rule": self._refit_block,
                "rules": self._refit_rules,
                "first_ordinal": self._first_ordinal,
                "newest": self._newest,
            }
        elif self._newest is not None:
            # By a task's place among the issue days: with `issue_days`, among the days of the listed weekdays alone.
            newest_days = None if state.weekdays is None else [state.test_days[day] for day in state.run_days]
            config["newest"] = self._newest.by_position(newest_days)
        return expanded_preds, config

    def _jobs(self, tasks: Iterable[tuple], first_day: datetime.date) -> Dict[Any, List[tuple]]:
        """The run's pool jobs: a day's tasks, or with `refit` a block's, the issue days of one anchor, whose units it fits once
        each. With "auto" a block of the coarsest member's rule, which holds its one fit and the finer members' fits of the same
        days. In the order of `tasks`."""
        block = self._refit_block
        jobs: Dict[Any, list] = {}
        for t in tasks:
            job = t[2] if block is None else refit_anchor(first_day + datetime.timedelta(days=t[2]), block)
            jobs.setdefault(job, []).append(t)
        return jobs

    def _collect(
        self, state: "_RunState", results: List[Dict], skipped: List[Tuple[tuple, str]], sink: "_Sink"
    ) -> None:
        """What a job gave back, into the run: its records through `sink`, then each skipped task counted (per window too) and
        its skip record through `sink`, with one example per reason. With checks the gate does it, writing each
        member-day's forecasts once the day is whole and has passed them (`models._checks.CheckGate`)."""
        if state.check_gate is not None:
            state.check_gate.collect(state, results, skipped, sink)
            return
        state.save(results, sink)
        for (hour, hz, day), outcome in skipped:
            detail = outcome.partition(": ")[2]
            where = f"period {hour}, horizon {hz}, run date {state.first_day + datetime.timedelta(days=day)}"
            state.skip((hour, hz, day), outcome, f"{where}: {detail}" if detail else where, sink)

    def _skip_records(
        self,
        store: Optional[ResultStore],
        first_day: datetime.date,
        run_positions: Optional[Dict[int, tuple]],
        plan: Optional[PredictorPlan],
        expanded: Dict[Tuple[int, int], List[str]],
    ) -> Optional[Callable[[tuple, str], Dict]]:
        """What builds the skip record of a task (`_worker.skip_record`), from the task and its skip reason (with its detail
        after ": "); None without a store. A task's window, day and list are read as the worker reads them (`run_positions`, the
        plan's assignment, or a fixed list's hash), its `actual` from the row it would have been issued from (null without one),
        and its `refit_anchor` is the block's anchor with `refit`, as its forecast's record has it, else its run date. Records
        held in memory get none: they are the forecasts alone."""
        if store is None:
            return None
        fixed = None if plan is not None else {key: list_hash(names) for key, names in expanded.items()}
        block = self._refit_block
        targets: Dict[Tuple[int, int], np.ndarray] = {}

        def build(task: tuple, outcome: str) -> Dict:
            hour, hz, day = task
            window, day_in_window, position = (None, day, day) if run_positions is None else run_positions[day]
            run_date = first_day + datetime.timedelta(days=day)
            row = issue_row(self._hour_days[hour], self._offset + day)
            actual = None
            if row is not None:
                column = targets.get((hour, hz))
                if column is None:  # as the worker reads it: the period's frame's target column, as float64
                    column = self._hour_data[hour][f"{self._target}_d+{hz}"].to_numpy(dtype=np.float64)
                    targets[(hour, hz)] = column
                actual = float(column[row])
            hashed = fixed[(hour, hz)] if plan is None else plan.hashes[int(plan.assignment[(hour, hz)][position])]
            anchor = run_date if block is None else refit_anchor(run_date, block)
            return skip_record(
                run_date, hour, hz, day_in_window, actual, self._freq, window, outcome, hashed, anchor.isoformat()
            )

        return build

    def _report_counts(self, planned: int, produced: int, skipped: Counter, examples: Dict[str, str]) -> None:
        """Make a shortfall of forecasts loud: a warning with the reasons, an error if nothing was produced."""
        if produced == planned:
            return
        reasons = "; ".join(f"{reason} x{n} (e.g. {examples.get(reason, '?')})" for reason, n in skipped.items())
        if produced == 0 and planned > 0:
            if _EMPTY_KEPT.get() > 0:  # a live issue's member: its skip records stand, and the ladder moves past it
                logger.warning(f"{self.name}: no forecast of the {planned} planned. Skipped: {reasons}")
                return
            raise RuntimeError(f"{self.name}: no forecasts produced ({planned} planned). Skipped: {reasons}")
        if _QUIET_SHORTFALL.get() > 0:  # a cut frame's run (`quiet_shortfall`): its later days have no data by design
            return
        logger.warning(f"{self.name}: produced {produced} of {planned} planned forecasts. Skipped: {reasons}")

    def _set_freq(self, freq: str) -> None:
        if freq not in _FREQ_TO_PERIODS:
            raise ValueError(f"Unsupported freq '{freq}'. Supported: {list(_FREQ_TO_PERIODS)}")
        self._freq = freq
        self._periods_per_day = _FREQ_TO_PERIODS[freq]

    def _check_inputs(
        self,
        data: pd.DataFrame,
        target: str,
        horizon: int,
        freq: str,
        information_set: Optional["InformationSet"] = None,
        test_start: Optional[str] = None,
        test_end: Optional[str] = None,
        plan: Optional[PredictorPlan] = None,
        availability: str = "raise",
        windows: Optional[RunWindows] = None,
        cut_rules: Optional["InformationSet"] = None,
        horizons: Optional[Sequence[int]] = None,
        weekdays: Optional[Sequence[int]] = None,
        stacklevel: int = 4,
        shared: Optional[_RunChecks] = None,
    ) -> Dict[Tuple[int, int], List[str]]:
        """Check the data contract before any fit and return the expanded predictors per (period, horizon).

        A model of day or pooled units (`_unit_kind`, `models._units`) is also held to what its units need, before any fit:
        `refit`, one list for every period of a horizon (a predictor function's for every period of an issue day), no
        `train_on="matching"` list; a day unit's predictors one value per local date on every date its fits train on
        (`_check_day_level`), a pooled unit's virtual `period` left out of the frame's and the information set's checks.

        `horizon` is the largest horizon and `horizons` the ones planned, every one from 1 to `horizon` if not given (see
        `run`). Targets, and the names refused as inputs, go up to `horizon` whatever is planned.

        Raises ValueError on a frequency mismatch, duplicate timestamps, reserved or colliding column names,
        a UTC index with existing day-lag (`_d-<k>`) columns, and missing or non-numeric predictors. `ModelPipeline` calls
        it for every model before running any. The row spacing is checked only on the days this run can read
        (`_contract.read_days`), or on the whole frame without a test window.

        When `information_set` is given, `availability` says what a predictor not known at issue time does: "raise" raises
        InformationSetError (a ValueError), "warn" keeps it for `_availability_listing`, and "none" doesn't look.

        A predictor function of `ctx` is checked through its `plan`, which `_plan_predictors` built after the same data
        contract checks; without one, this builds one to check and drops it.

        `windows` checks the days of its windows, once, in place of [test_start, test_end], and keeps what `availability`
        "warn" lists for each of them in `_window_listings`.

        A model with `newest_target="published"` raises without an information set (or `cut_rules`, see `run`) and without a
        rule for the target, at every level. Its training target isn't checked: what it trains on is known by construction.

        `weekdays` (`resolve_issue_days` of a run's `issue_days`) checks and lists the issue days of those weekdays alone: what a
        forecast of another weekday would read late is no use of this run's.

        `stacklevel` is that of the warning about a midnight stamp (`_contract.warn_about_a_midnight_stamp`): 4 attributes it to
        the caller of the method that calls this one. `shared` is the `_RunChecks` of a pipeline run, which checks the frame
        contract once for all its models.
        """
        self._set_freq(freq)
        _contract.check_has_rows(data)
        information_set, cut_rules = self._rules_for(data, information_set, cut_rules)
        horizons = tuple(range(1, horizon + 1)) if horizons is None else tuple(horizons)
        self._availability_listing = []
        self._window_listings = {}
        issued = self._days_of(test_start, test_end, windows)
        rules = self._cut_rules(information_set, cut_rules)
        # At "none" the rules still decide what these read; a fixed list on "d-1" targets reads none.
        by_rules = self._ctx_fn is not None or self._known_only or history_spec_of(self, target) is not None
        if rules is not None and (availability != "none" or self.newest_target == "published" or by_rules):
            rules.check_naive_frame(data)
        newest = self._newest_targets(
            data,
            target,
            horizon,
            freq,
            self._cut_rules(information_set, cut_rules),
            issued,
        )
        kind = unit_kind(self)
        self._check_row_target_support(kind)
        if self._ctx_fn is None:  # a predictor function's lists are known after its plan, below
            fixed = self._precompute_expanded_predictors(horizons)
            if kind != PERIOD:
                check_unit_settings(self, data, fixed.values())
                check_lists_by_period(self.name, horizons, self._periods_per_day, fixed=fixed)
            # `normalise_by`'s column is read on the training rows too (`_row_target.with_columns`: the lists themselves
            # without it); `zero_when`'s on the issue row alone.
            reads = _row_target.with_columns(self, fixed, _row_target.SCALE)
            self._check_reaches_back(data, test_start, test_end, windows, weekdays, horizons, newest, reads, None)
        # A model that fits nothing has no training target to check.
        check_target = self.newest_target == "d-1" and not self._fits_nothing
        if self._ctx_fn is not None:
            if plan is None:
                plan = self._plan_predictors(
                    data,
                    target,
                    horizon,
                    freq,
                    information_set,
                    test_start,
                    test_end,
                    availability=availability,
                    windows=windows,
                    cut_rules=cut_rules,
                    horizons=horizons,
                    weekdays=weekdays,
                    stacklevel=stacklevel,
                    shared=shared,
                )
            expanded = plan.names_by_pair()
            if kind != PERIOD:
                check_unit_settings(self, data)
                check_plan_for_units(self, plan)
                check_lists_by_period(self.name, horizons, self._periods_per_day, plan=plan)
            # A per-row target's columns are inputs the model reads, never a list's (`_row_target.with_columns`: the lists
            # themselves without one); `normalise_by`'s alone is read on the training rows.
            back = _row_target.with_columns(self, expanded, _row_target.SCALE)
            self._check_reaches_back(data, test_start, test_end, windows, weekdays, horizons, newest, None, plan)
            self._used_predictors = _contract.check_predictors(
                data, _row_target.with_columns(self, expanded), target, horizon
            )
            self._check_zero_values(data, horizons, issued, weekdays)
            _contract.warn_about_a_midnight_stamp(
                data.index,
                freq,
                self._used_predictors,
                self._cut_rules(information_set, cut_rules),
                self.name,
                stacklevel=stacklevel,
            )
            self._warn_about_step_filled(data, target, freq, information_set, cut_rules, stacklevel, plan.queried)
            if kind == DAY:
                self._check_day_level(data, freq, test_start, test_end, windows, weekdays, horizons, newest)
            if information_set is not None and availability == "raise":
                plan.check(target, self.name)
            elif information_set is not None and availability == "warn":
                self._availability_listing = plan.listing(target, self.name)
                if windows is not None:
                    self._window_listings = self._plan_window_listings(plan, target, windows)
            # The plan judges its lists; a per-row target's columns are judged beside it, as a fixed list's are.
            self._judge_row_targets(
                data,
                target,
                freq,
                information_set,
                test_start,
                test_end,
                availability,
                windows,
                weekdays,
                newest,
                issued,
                horizons,
            )
            plan.release()
            self._check_history(
                data, target, horizons, freq, information_set, test_start, test_end, availability, windows, weekdays
            )
            self._check_chained(data, back, information_set, availability, issued, weekdays, newest)
            return expanded
        self._check_frame(data, target, horizon, freq, test_start, test_end, windows, newest, shared)
        expanded = fixed
        # `normalise_by`'s column is checked as the lists' names are, on the issue row and the training rows, and both per-row
        # target columns are read as inputs (`_used_predictors`), never as regressors: `expanded` stays the lists. `zero_when`'s
        # is judged on the issue row alone (`_judge_row_targets`).
        checked = _row_target.with_columns(self, self._checked_lists(expanded), _row_target.SCALE)
        self._used_predictors = _contract.check_predictors(
            data, _row_target.with_columns(self, checked, _row_target.ZERO), target, horizon
        )
        self._check_zero_values(data, horizons, issued, weekdays)
        _contract.warn_about_a_midnight_stamp(
            data.index,
            freq,
            self._used_predictors,
            self._cut_rules(information_set, cut_rules),
            self.name,
            stacklevel=stacklevel,
        )
        self._warn_about_step_filled(data, target, freq, information_set, cut_rules, stacklevel)
        if kind == DAY:
            self._check_day_level(data, freq, test_start, test_end, windows, weekdays, horizons, newest)
        found, by_window = self._judge_lists(
            checked,
            data,
            target,
            freq,
            information_set,
            test_start,
            test_end,
            availability,
            windows,
            weekdays,
            newest,
            issued,
            check_target,
        )
        if found is not None:
            self._availability_listing = found
            self._window_listings = by_window
        self._judge_row_targets(
            data,
            target,
            freq,
            information_set,
            test_start,
            test_end,
            availability,
            windows,
            weekdays,
            newest,
            issued,
            horizons,
            judged=checked,
        )
        self._check_history(
            data, target, horizons, freq, information_set, test_start, test_end, availability, windows, weekdays
        )
        self._check_chained(data, checked, information_set, availability, issued, weekdays, newest)
        return expanded

    def _check_chained(
        self,
        data: pd.DataFrame,
        lists: Dict[Tuple[int, int], List[str]],
        information_set: Optional["InformationSet"],
        availability: str,
        issued: Optional[Sequence[datetime.date]],
        weekdays: Optional[Sequence[int]],
        newest: Optional[NewestTargets],
    ) -> None:
        """The checks of columns read from another pipeline's forecasts (`models._chained`): their coverage of the rows the fits
        read, on the run's issue days (those of `weekdays`) and of the periods their lists are read at (every period for a model
        of day or pooled units), and their upstream's own lateness, listed at "warn" beside the model's listing. What it finds of them goes to the manifest
        (`_chained_record`), with the upstream models a search chose behind anything the model reads, a sequence model's series
        and a per-row target's columns included (`_chained_searches`, over `_used_predictors`)."""
        days = None if issued is None else listed_days(issued, weekdays)
        rows = None
        if days:
            rows = self._training_rows(newest, self._reach_window(data, days), frame_first_day(data.index))
        found = _chained.check(
            self.name,
            data,
            lists,
            information_set,
            availability,
            days,
            rows,
            self._freq,
            unit_kind(self) != PERIOD,
            kept=self._chained_kept(data, lists),
        )
        self._chained_record = found.record
        read = [*self._used_predictors, *(name for names in lists.values() for name in names)]
        self._chained_searches = _chained.searches(information_set, dict.fromkeys(read)) or None
        if found.listing:  # every issue day reads the upstream: each window's listing has its rows too
            self._availability_listing = sort_rows([*self._availability_listing, *found.listing])
            self._window_listings = {
                window: sort_rows([*listed, *found.listing]) for window, listed in self._window_listings.items()
            }

    def _chained_kept(
        self, data: pd.DataFrame, lists: Dict[Tuple[int, int], List[str]]
    ) -> Optional[Dict[int, np.ndarray]]:
        """Horizon -> which rows of `data` the coverage of chained inputs counts (`_chained.check(kept=)`), for a model that
        drops some of its fits' rows whatever the upstream holds (`ShapeModel`'s rows whose target date isn't native); None,
        here, counts every row the fits read."""
        return None

    def _judge_lists(
        self,
        checked: Dict[Tuple[int, int], List[str]],
        data: pd.DataFrame,
        target: str,
        freq: str,
        information_set: Optional["InformationSet"],
        test_start: Optional[str],
        test_end: Optional[str],
        availability: str,
        windows: Optional[RunWindows],
        weekdays: Optional[Sequence[int]],
        newest: Optional[NewestTargets],
        issued: Optional[Sequence[datetime.date]],
        check_target: bool,
        issue_row_only: bool = False,
    ) -> Tuple[Optional[List[Dict]], Dict[str, List[Dict]]]:
        """The information set's verdict on fixed lists `checked` (period, horizon) -> names, as `_check_inputs` reads a model's
        own: on the run's issue days (those of `weekdays`), each name on the issue row and, for a rule that changes over time,
        on the training rows (`_training_rows`), and with `check_target` the newest training target, on the anchors with
        `refit`. At "raise" a late name raises; at "warn" it returns (the run's listing, each window's); otherwise (None, {}).
        A predictor function's plan judges its own lists; this judges a per-row target's columns beside it. `issue_row_only`
        judges the names on the issue row alone, whatever their rules (`zero_when`'s column, which no training row reads)."""
        days = None if windows is None else windows.issue_days(weekdays)
        if days is None and weekdays is not None and test_start is not None and test_end is not None:
            days = [day.isoformat() for day in listed_days(_test_days(test_start, test_end), weekdays)]
        # With `refit` the newest training target is checked on the anchors, where a unit's rows are cut.
        on_anchors = check_target and self.refit is not None
        check_target = check_target and self.refit is None
        window = self._reach_window(data, issued)
        rows = None if issue_row_only else self._training_rows(newest, window, frame_first_day(data.index))
        if information_set is not None:
            check, late_uses = self._issue_time_checks(information_set)
        # On the issue row alone by design, whatever the rules over time: the check's warning that it judged no more is no news.
        quiet = warnings.catch_warnings() if issue_row_only else contextlib.nullcontext()
        with quiet:
            if issue_row_only:
                warnings.filterwarnings("ignore", message=r"The rules of .* change over time", category=UserWarning)
            if information_set is not None and availability == "raise":
                check(
                    checked,
                    target,
                    freq,
                    data.index,
                    test_start,
                    test_end,
                    model_name=self.name,
                    issue_days=days,
                    check_target=check_target,
                    training_rows=rows,
                )
                if on_anchors:
                    self._target_on_anchors(
                        information_set.check, checked, target, freq, data.index, test_start, test_end, days, window
                    )
            elif information_set is not None and availability == "warn":
                uses = late_uses(
                    checked,
                    target,
                    freq,
                    data.index,
                    test_start,
                    test_end,
                    model_name=self.name,
                    issue_days=days,
                    check_target=check_target,
                    training_rows=rows,
                )
                if on_anchors:
                    uses += self._target_on_anchors(
                        information_set.late_uses, checked, target, freq, data.index, test_start, test_end, days, window
                    )
                by_window: Dict[str, List[Dict]] = {}
                for name, (start, end) in windows.periods if windows is not None else ():
                    listed = None if weekdays is None else RunWindows.fixed(None, (start, end)).issue_days(weekdays)
                    window_uses = late_uses(
                        checked,
                        target,
                        freq,
                        data.index,
                        start,
                        end,
                        model_name=self.name,
                        check_target=check_target,
                        training_rows=rows,
                        **({} if listed is None else {"issue_days": listed}),
                    )
                    if on_anchors:
                        window_uses += self._target_on_anchors(
                            information_set.late_uses, checked, target, freq, data.index, start, end, listed, window
                        )
                    by_window[name] = listing_rows(window_uses)
                return listing_rows(uses), by_window
            return None, {}

    def _judge_row_targets(
        self,
        data: pd.DataFrame,
        target: str,
        freq: str,
        information_set: Optional["InformationSet"],
        test_start: Optional[str],
        test_end: Optional[str],
        availability: str,
        windows: Optional[RunWindows],
        weekdays: Optional[Sequence[int]],
        newest: Optional[NewestTargets],
        issued: Optional[Sequence[datetime.date]],
        horizons: Sequence[int],
        judged: Optional[Dict[Tuple[int, int], List[str]]] = None,
    ) -> None:
        """Judge the per-row target's columns (`_judge_lists`) beside lists judged already, and add what "warn" lists to the
        model's listings, less the rows they hold already: `normalise_by`'s on the issue row and the training rows, unless
        `judged` (a fixed path's lists, which hold it) is given; `zero_when`'s on the issue row alone, where `judged` doesn't
        hold it at that (period, horizon) (judged there as a predictor or scale is judged, on the training rows too)."""
        periods = self._periods_per_day
        groups = []
        if judged is None:
            groups.append((_row_target.column_lists(self, periods, horizons, _row_target.SCALE), False))
        zero = _row_target.column_lists(self, periods, horizons, _row_target.ZERO)
        if judged is not None:
            zero = {key: [name for name in names if name not in judged.get(key, ())] for key, names in zero.items()}
        groups.append((zero, True))
        for lists, issue_row_only in groups:
            if not any(lists.values()):
                continue
            found, by_window = self._judge_lists(
                lists,
                data,
                target,
                freq,
                information_set,
                test_start,
                test_end,
                availability,
                windows,
                weekdays,
                newest,
                issued,
                check_target=False,
                issue_row_only=issue_row_only,
            )
            if found is not None:
                self._availability_listing = _without_repeats(self._availability_listing, found)
                for name, rows in by_window.items():
                    self._window_listings[name] = _without_repeats(self._window_listings.get(name, []), rows)

    def _check_zero_values(
        self,
        data: pd.DataFrame,
        horizons: Sequence[int],
        issued: Optional[Sequence[datetime.date]],
        weekdays: Optional[Sequence[int]],
    ) -> None:
        """A ValueError (`_row_target.check_zero_values`) if `zero_when`'s column holds a value other than 0, 1 or missing on a
        row of the run's issue days (of `weekdays`); nothing without `zero_when` or without issue days."""
        columns = _row_target.zero_columns(self, horizons)
        if not columns or issued is None:
            return
        days = [day for day in issued if weekdays is None or day.weekday() in weekdays]
        _row_target.check_zero_values(self.name, data, columns, days)

    def _check_row_target_support(self, kind: str) -> None:
        """A ValueError where the model's per-row target (`normalise_by`, `bounds`, `zero_when`, `models._row_target`) has no
        seam to go through: a model of day units (one fit of every period's target of a date, from day-level rows, whose targets
        aren't one row's), a model that reads history (`models._history`: its fits read series, not rows), and a model that fits
        nothing (`_fits_nothing`) has no target to divide and no fit to replace, so it takes `bounds` alone. Nothing without
        one. `ResidualModel` and `PooledModel` refuse them when they are built."""
        given = [key for key in _row_target.PARAMETERS if getattr(self, key, None) is not None]
        if not given:
            return
        if self._fits_nothing and set(given) - {"bounds"}:
            raise ValueError(
                f"{self.name}: {', '.join(key for key in given if key != 'bounds')} divides a fit's training targets or replaces "
                f"its fit, and {type(self).__name__} fits nothing: it takes bounds alone"
            )
        if kind == DAY:
            raise ValueError(
                f"{self.name}: {', '.join(given)} isn't supported for a model of day units ({type(self).__name__} "
                "fits every period of a date at once); use a model of period or pooled units (TorchModel(output='period'), "
                "HistGBModel, a linear model)"
            )
        if reads_history(self):
            raise ValueError(
                f"{self.name}: {', '.join(given)} isn't supported for a model that reads history (series, `_history_spec`): "
                "its fits read series, not the rows a per-row target divides and clips"
            )

    def _check_history(
        self,
        data: pd.DataFrame,
        target: str,
        horizons: Sequence[int],
        freq: str,
        information_set: Optional["InformationSet"],
        test_start: Optional[str],
        test_end: Optional[str],
        availability: str,
        windows: Optional[RunWindows],
        weekdays: Optional[Sequence[int]],
    ) -> None:
        """For a model that reads history (`models._history.reads_history`), after its lists' checks: its series are inputs it
        reads (`_used_predictors`: the manifest hashes them, `report.vintages()` lists them, `verify` perturbs them), and with
        an information set a series late on an issue day of the run (a known-ahead one not known through the target day, a past
        one not as far as the target's context) is refused at availability "raise" and listed at "warn", one row per series
        (`results.availability.history_rows`), from the accessor's cuts alone. A spec whose `newest_target` isn't the model's
        is refused: `verify` holds the model to its own. Nothing for any other model."""
        spec = history_spec_of(self, target)
        if spec is None:
            return
        if spec.newest_target != self.newest_target:
            raise ValueError(
                f"{self.name}: its history is cut with newest_target={spec.newest_target!r} and the model has "
                f"newest_target={self.newest_target!r}: `verify` holds it to the model's, so `_history_spec` must give the "
                "model's newest_target"
            )
        self._used_predictors = list(dict.fromkeys([*self._used_predictors, *spec.past, *spec.known_ahead]))
        if information_set is None or availability == "none" or test_start is None or test_end is None:
            return
        cuts = information_set.for_frame(data)

        def batches(start: str, end: str) -> List[Any]:
            days = [day for day in _test_days(start, end) if weekdays is None or day.weekday() in weekdays]
            return list(history_batches(spec, data, days, cuts, freq, horizons, arrays=False).values())

        if windows is None:
            found = batches(test_start, test_end)
            by_window = {}
        else:
            by_window = {name: batches(start, end) for name, (start, end) in windows.periods}
            found = [batch for window in by_window.values() for batch in window]
        if availability == "raise":
            late = {name: days for batch in found for name, days in batch.late().items()}
            if late:
                shown = "; ".join(
                    f"{name} on {len(days)} issue day(s), e.g. {days[0]}" for name, days in sorted(late.items())
                )
                raise InformationSetError(
                    f"{self.name}: series not known at the issue time as far as its forecasts read them: {shown}. A known-ahead "
                    "series must be known through the end of the target day, a past one as far as the target's context (or "
                    'NaN after its newest step, with a backend that takes missing values). availability="warn" lists them.'
                )
            return
        self._availability_listing = [*self._availability_listing, *history_rows(found)]
        for name, window in by_window.items():
            self._window_listings[name] = [*self._window_listings.get(name, []), *history_rows(window)]

    def _checked_lists(self, expanded: Dict[Tuple[int, int], List[str]]) -> Dict[Tuple[int, int], List[str]]:
        """What the frame's and the information set's checks read of the expanded lists: a pooled unit's without the virtual
        `period`, known by construction (`_units.without_feature`). `ResidualModel` leaves out its base's forecasts too."""
        return expanded if unit_kind(self) != POOLED else without_feature(expanded)

    def _checked_inputs(
        self,
        data: pd.DataFrame,
        target: str,
        horizon: int,
        freq: str,
        information_set: Optional["InformationSet"] = None,
        test_start: Optional[str] = None,
        test_end: Optional[str] = None,
        plan: Optional[PredictorPlan] = None,
        availability: str = "raise",
        windows: Optional[RunWindows] = None,
        cut_rules: Optional["InformationSet"] = None,
        horizons: Optional[Sequence[int]] = None,
        weekdays: Optional[Sequence[int]] = None,
        shared: Optional[_RunChecks] = None,
    ) -> _Checked:
        """`_check_inputs`, with what it found and the run it checked, for `run(checked=...)`: `ModelPipeline` checks every
        model before any runs, and each run then uses its check, and checks the frame contract once for all of them (`shared`).
        Its warnings are attributed as `_check_inputs`' own, to the caller of the method that calls this one."""
        expanded = self._check_inputs(
            data,
            target,
            horizon,
            freq,
            information_set,
            test_start,
            test_end,
            plan=plan,
            availability=availability,
            windows=windows,
            cut_rules=cut_rules,
            horizons=horizons,
            weekdays=weekdays,
            stacklevel=5,
            shared=shared,
        )
        self._check_series(data, target, freq)
        run = _Checked.run_of(
            self,
            data,
            target,
            horizon,
            horizons,
            freq,
            information_set,
            test_start,
            test_end,
            plan,
            availability,
            windows,
            cut_rules,
            weekdays,
        )
        return _Checked(
            expanded,
            tuple(self._used_predictors),
            self._availability_listing,
            self._window_listings,
            run,
            getattr(self, "_chained_record", None),
            getattr(self, "_chained_searches", None),
        )

    def _check_series(self, data: pd.DataFrame, target: str, freq: str) -> None:
        """Nothing here: `FoundationModel` refuses a run that couldn't read its series, before any model of a pipeline runs."""

    def _check_settings(self) -> Tuple[Any, ...]:
        """What of the model its inputs' check reads, or could, frozen for comparing by value (`_Checked.run_of`): its class,
        name, predictors (the list, a `(horizon)` function, a function of `ctx`), training window, refit rule, newest target,
        binary-column rule, scaler, whether it fits nothing or forecasts what is known only, `_model_kwargs` and the per-row
        target (`normalise_by`, `bounds`, `zero_when`)."""
        return _frozen(
            (
                type(self),
                self.name,
                self.predictors,
                self._predictors_fn,
                self._ctx_fn,
                self.training_window,
                self.refit,
                self.newest_target,
                self.binary_mask,
                self.scaler,
                self._fits_nothing,
                self._known_only,
                self._model_kwargs,
                tuple(getattr(self, key, None) for key in _row_target.PARAMETERS),
            )
        )

    def _why_short_fits(self) -> Optional[str]:
        """The setting that accepts fits on fewer days than the training window says, as a clause for the warning, or None: a frame
        that starts too late for a window is then refused (`_check_reaches_back`), as it always is in a search."""
        return self._short_fits_accepted

    def _lists_read(
        self,
        lists: Optional[Dict[Tuple[int, int], List[str]]],
        plan: Optional[PredictorPlan],
        issued: Sequence[datetime.date],
        by_period: bool,
    ) -> Dict[Tuple[Optional[int], int], Dict[Tuple[str, ...], Optional[np.ndarray]]]:
        """(period, horizon) -> each distinct list its training rows are read with and which of the `issued` days use it (None
        for all of them): the fixed `lists`, or a predictor function's from its `plan`, day by day, with the column of
        `normalise_by`, which the training rows hold too. Under (None, horizon), of every period, unless `by_period`."""
        out: Dict[Tuple[Optional[int], int], Dict[Tuple[str, ...], Optional[np.ndarray]]] = {}
        if plan is None:
            for (period, horizon), names in lists.items():
                out.setdefault((period if by_period else None, horizon), {})[tuple(names)] = None
            return out
        places = np.array([plan.position_of(day.isoformat()) for day in issued], dtype=np.int64)
        for (period, horizon), ids in plan.assignment.items():
            more = _row_target.columns_at(self, horizon, _row_target.SCALE)
            uses = out.setdefault((period if by_period else None, horizon), {})
            used = np.asarray(ids)[places]
            for list_id in np.unique(used).tolist():
                names = tuple(dict.fromkeys([*(plan.lists[list_id] if list_id >= 0 else ()), *more]))
                on = used == list_id
                uses[names] = on if uses.get(names) is None else uses[names] | on
        return out

    def _check_reaches_back(
        self,
        data: pd.DataFrame,
        test_start: Optional[str],
        test_end: Optional[str],
        windows: Optional[RunWindows],
        weekdays: Optional[Sequence[int]],
        horizons: Sequence[int],
        newest: Optional[NewestTargets],
        lists: Optional[Dict[Tuple[int, int], List[str]]],
        plan: Optional[PredictorPlan],
    ) -> None:
        """A ValueError if the frame starts after the earliest row a fit of the run trains on, or so close before it that its
        predictors' lags aren't there yet, naming the day it must start on.

        A fit of (period p, horizon h) made on day a trains on the rows dated in `training_span(a, W, h, k)`, k its newest target
        read on a (-1 with `newest_target="d-1"`). Without `refit` a is each issue day, validation and test; with it the anchors of
        the issue days, the first of which can be up to a year before the test starts, so a frame that is long enough for
        `refit=None` can be too short for a refit model. On a frame that starts later those fits would train on fewer days than
        `training_window` says, silently: the forecasts move, and a comparison keeps identical keys and counts. A matching list
        filters the same span, so it needs no more.

        With a list of training windows each member's fits are checked, on the anchors of its own rule (`_refit_rules`: with
        `"auto"` a long member's anchor can be 6 days before a short one's). An `"expanding"` member trains on whatever the frame
        has from its first date, so it asks for nothing, and neither does a model that fits nothing: those are refused only when
        an issue day itself is before the frame.

        A predictor that looks back (`price_d-6`, an hour lag, a rolling statistic: `_days_back`) holds on that row an older
        value, which a frame built from the row's date doesn't have: the row would have a missing predictor and drop out of the
        fit, as silently. So the earliest row must be dated where the values start (`_FrameHead.holds_from`), as the forecast's
        own list has them (`_lists_read`). A lag built before the frame was cut is there from the first row and asks for nothing.

        The day named has every predictor's `_days_back` before the earliest row, on the frame's own clock, which is exact for a
        frame built from it: a day later drops a row some fit trains on. It is a day or more early only for a rolling statistic
        that takes fewer days than its window (`min_days`), a lag the frame holds, an hour lag under `"published"` that no late
        period needs whole, and a value no frame has (the rolling maximum of a lag, over the hour a spring switch skips).

        One frame is refused though every fit has its rows. Under `"published"` with a target known hours after its slot, the late
        periods' newest target is a day older than the early ones', and so is their first row. A frame that starts on that date
        after midnight but before those periods (at 01:00 to 03:00, say) is asked for the whole date, since the periods are held
        to one first date.

        A model whose settings accept shorter fits (`_why_short_fits`) warns instead, except in a search (`_searched`), which is
        held to every day of its validation period: a day this rung leaves out is a dearer one's."""
        if windows is not None:
            days = windows.calendar_days() if self._searched else windows.issue_days(weekdays)
            issued = [datetime.date.fromisoformat(day) for day in days]
        elif test_start is None or test_end is None:
            return
        else:
            issued = listed_days(_test_days(test_start, test_end), weekdays)
        if not issued or not len(data.index):
            return
        starts = _contract.wall_clock(data.index).min().date()
        first = min(issued)
        read = self._lists_read(lists, plan, issued, by_period=newest is not None)
        found: List[_FirstRow] = []
        for width, rule in zip(self._members, self._refit_rules):
            if width == EXPANDING or self._fits_nothing:
                continue
            fitted = issued if rule is None else [refit_anchor(day, rule) for day in issued]
            days = np.array([day.toordinal() for day in fitted], dtype=np.int64)
            for (period, horizon), uses in read.items():
                rows, _ = training_span(days, width, int(horizon), -1 if newest is None else newest.at(period, days))
                for names, on in uses.items():
                    at = int(np.argmin(rows)) if on is None else int(np.flatnonzero(on)[np.argmin(rows[on])])
                    found.append(_FirstRow(int(rows[at]), issued[at], int(horizon), width, rule, names))
        back = {names: _days_back(names) for uses in read.values() for names in uses}
        zone = data.index.tz
        if not found:
            # Nothing asks for a day but the first forecast's own row, and an expanding window's one training row.
            if starts > first:
                row = first.toordinal() - (0 if self._fits_nothing else 1 + max(int(h) for h in horizons))
                lag, _ = _days_back((name for names in back for name in names), row, zone)
                needed = datetime.date.fromordinal(row - lag)
                raise ValueError(
                    f"{self.name}: the first forecast is issued on {first}, but the frame starts on {starts}. Start the frame on "
                    f"{needed} or earlier{'' if self._fits_nothing else ' (one training row; an expanding window trains on every row before)'}, "
                    "or the test later."
                )
            return
        needed = min(one.row - back[one.names][0] for one in found)
        if starts.toordinal() < needed - 1:  # a day to spare: the first date may not be whole
            return
        head = _FrameHead(data, self._freq)
        holds = {names: head.holds_from(names) for names in back}
        worst = max(found, key=lambda one: (holds[one.names] - one.row, back[one.names][0] - one.row))
        short = holds[worst.names] - worst.row
        if short <= 0:
            return
        validation = None if windows is None else windows.validation
        kind = "validation " if validation and validation[0] <= worst.issued.isoformat() <= validation[1] else ""
        # On the frame's clock: an elapsed lag across a 23-hour day reads one date further back than `back` says.
        needed = min(row - _days_back(names, row, zone)[0] for names, row in {(one.names, one.row) for one in found})
        needed = datetime.date.fromordinal(min(needed, head.whole.toordinal() - 1))
        lag, lagged = _days_back(worst.names, worst.row, zone)
        row = datetime.date.fromordinal(worst.row)
        read_on = "" if not lag else f", and its {lagged} reads {lag} day{'s' if lag > 1 else ''} before that"
        begins = f"the frame starts on {starts}"
        if head.whole != head.first:
            begins += f" at {head.at:%H:%M}, so its first whole day is {head.whole}"
        width, rule = worst.width, worst.rule
        if rule is not None:
            which = "" if self.refit != REFIT_AUTO else f" (training window {width}, refit {rule!r})"
            later = "give a later refit_from" if rule_name(rule) == REFIT_ONCE else f"the {kind or 'test '}later"
            message = (
                f"{self.name}: with refit={self.refit!r} the forecasts issued from {first} on are fitted on their refit days, the "
                f"first {refit_anchor(first, rule)}{which}, and the earliest row they train on is dated {row}{read_on}, but "
                f"{begins}: that block would train on fewer days. Start the frame on {needed} or earlier, or {later}."
            )
        else:
            window = f"training_window={width}" if len(self._members) == 1 else f"its {width}-day training window"
            later = f"issue the first {kind}forecast at least {short} day{'s' if short > 1 else ''} later"
            if width > short:
                ways = (
                    f", {later}, or give a training window of at most {width - short} days or training_window='expanding', which "
                    "trains on every row the frame has."
                )
            else:  # no row of the window is there whole, so no other window helps
                ways = f", or {later}."
            message = (
                f"{self.name}: with {window} the {kind}forecast issued on {worst.issued} at horizon {worst.horizon} trains on rows "
                f"from {row}{read_on}, but {begins}: it would train on fewer days than the window says. Start the frame on "
                f"{needed} or earlier{ways}"
            )
        accepted = None if self._searched else self._why_short_fits()
        if accepted is not None:
            warnings.warn(f"{message} It runs as asked: {accepted}.", UserWarning, stacklevel=outside_stacklevel())
            return
        raise ValueError(message)

    def _check_day_level(
        self,
        data: pd.DataFrame,
        freq: str,
        test_start: Optional[str],
        test_end: Optional[str],
        windows: Optional[RunWindows],
        weekdays: Optional[Sequence[int]],
        horizons: Sequence[int],
        newest: Optional[NewestTargets],
    ) -> None:
        """A ValueError (`_units.check_day_level`) if a predictor of a day unit holds two finite values on one local date its
        fits train on: from the earliest first date of `training_span(a, W, h, k)` over the run's anchors, windows, horizons
        and (under `"published"`, each with its own k on the anchor) periods, an `"expanding"` window from the frame's first
        date, to the latest last one; or every date of the frame without a test period (`verify` checks each model so first).

        Not the issue dates: a probe of `verify` perturbs what is unknown, or fresh, at the issue time cell by cell, which the
        issue date's and the later dates' rows hold, and a check there would refuse the probe's own run. The dates a fit trains
        on are D - 1 or earlier and stay as they are, so the probes see what the run sees. A column that changes with the period
        is caught on any of them."""
        names = list(self._used_predictors)
        if windows is None and (test_start is None or test_end is None):
            check_day_level(data, names, freq, self.name)
            return
        if windows is not None:
            issued = windows.issue_days(weekdays)
        else:
            issued = [day.isoformat() for day in listed_days(_test_days(test_start, test_end), weekdays)]
        if not issued or not len(data.index):
            return
        frame_first = _contract.wall_clock(data.index).min().date().toordinal()
        firsts, lasts = [], []
        for member, rule in zip(self._members, self._refit_rules):
            anchors = np.array([day.toordinal() for day in refit_anchors(issued, rule)], dtype=np.int64)
            k = -1  # or each period's on each anchor, (periods, anchors)
            if newest is not None:
                k = np.stack([np.atleast_1d(newest.at(period, anchors)) for period in range(self._periods_per_day)])
            for horizon in horizons:
                last = np.minimum(anchors + k - int(horizon), anchors - 1)
                lasts.append(int(last.max()))
                firsts.append(frame_first if member == EXPANDING else int((last - member + 1).min()))
        span = (datetime.date.fromordinal(min(firsts)), datetime.date.fromordinal(max(lasts)))
        check_day_level(data, names, freq, self.name, span)

    def _target_on_anchors(
        self,
        method: Callable,
        expanded: Dict[Tuple[int, int], List[str]],
        target: str,
        freq: str,
        index: pd.DatetimeIndex,
        test_start: Optional[str],
        test_end: Optional[str],
        issue_days: Optional[Sequence[str]],
        window: Optional[int] = None,
    ) -> Any:
        """`method` (an information set's `check` or `late_uses`) of the newest training target alone, for a model with `refit`:
        on the anchors of the issue days (`issue_days`, else every day from `test_start` to `test_end`), since a unit's rows are
        cut as of the issue time on its anchor; with `"auto"` on the anchors of every member's rule. Without days to read anchors
        from, on every day of the frame, as before.
        `window` is the one a fit reads back (`_reach_window`), the model's int window if not given; no target before the frame's
        first local date is judged, having no row there. With `"auto"` an anchor's targets are those of the windows refitted on it
        (`_member_spans`): a daily anchor reads back by the short windows alone."""
        boundary = {pair: [] for pair in expanded}
        # The targets of a unit's rows, back from its anchor.
        window = max(self._members) if window is None else window
        rows = TrainingRows(window, first_day=frame_first_day(index), members=self._member_spans(window))
        if issue_days is None and (test_start is None or test_end is None):
            return method(boundary, target, freq, index, test_start, test_end, model_name=self.name, training_rows=rows)
        issued = issue_days if issue_days is not None else [day.isoformat() for day in _test_days(test_start, test_end)]
        anchors = [day.isoformat() for day in self._anchor_days(issued)]
        return method(boundary, target, freq, index, model_name=self.name, issue_days=anchors, training_rows=rows)

    def _training_rows(
        self, newest: Optional[NewestTargets], window: Optional[int] = None, first_day: Optional[str] = None
    ) -> TrainingRows:
        """The rows a fit of this model reads (`TrainingRows`), for checking a column whose rule changes over time on them too:
        the window, a newest target before D - 1 under `"published"`, and with `refit` the refit day, whose fit a forecast uses:
        its rows are those of a forecast issued on it (`training_span(a, W, h, k(a))`), as of the issue time on D. `window` is the
        one a fit reads back (`_reach_window`), the model's int window if not given; `first_day` the frame's first local date
        (`frame_first_day`), before which no row exists to judge.

        With `"auto"` each member's own rows are judged, from its own anchor (`_member_spans`), and no row between them that no
        member reads."""
        window = max(self._members) if window is None else window
        return TrainingRows(
            window,
            reach=0 if newest is None else newest.reach,
            to_issue=self.newest_target == "published",
            refit=self._refit_block,
            first_day=first_day,
            members=self._member_spans(window),
        )

    def _member_spans(self, window: int) -> Tuple[Tuple[int, Optional[str]], ...]:
        """(window, refit rule) of each training window where they refit on different rules (`"auto"`), what
        `TrainingRows(members=)` judges: an `"expanding"` member's window is `window`, the reach (`_reach_window`). Empty when every
        member has one rule, whose largest window holds every other's rows from the same anchor."""
        rules = self._refit_rules
        if len(set(rules)) <= 1:
            return ()
        return tuple((window if member == EXPANDING else member, rule) for member, rule in zip(self._members, rules))

    def _reach_window(self, data: pd.DataFrame, issue_days: Optional[Sequence[Any]] = None) -> int:
        """The window of the rows a fit of this model can read, as one int, for whatever asks which days a fit reads (the checks
        of rules over time, a predictor function's plan): the model's window, or with a list the largest int member. With an
        `"expanding"` member at least the days from the frame's first local date to the last of `issue_days` (the frame's last
        date if not given), plus one, which puts every span's start before the frame. What selects rows takes each member's
        own (`member_window`)."""
        widths = [member for member in self._members if member != EXPANDING]
        if EXPANDING not in self._members:
            return max(widths)
        local = _contract.wall_clock(data.index)
        if not len(local):
            return max(widths, default=1)
        days = [pd.Timestamp(day).date() for day in issue_days] if issue_days else [local.max().date()]
        return max([*widths, (max(days) - local.min().date()).days + 1])

    @staticmethod
    def _days_of(
        test_start: Optional[str], test_end: Optional[str], windows: Optional[RunWindows]
    ) -> Optional[List[datetime.date]]:
        """The issue days of a run, or None if it doesn't say: with windows every day of them, also those `validation_every`
        skips, which a run plans on (`RunWindows.calendar_days`)."""
        if windows is not None:
            return [datetime.date.fromisoformat(day) for day in windows.calendar_days()]
        if test_start is None or test_end is None:
            return None
        return _test_days(test_start, test_end)

    def _plan_window_listings(self, plan: PredictorPlan, target: str, windows: RunWindows) -> Dict[str, List[Dict]]:
        """What each window uses. A run of one window uses what the whole plan does, whether or not its cells are gone."""
        if len(windows.periods) == 1:
            return {windows.periods[0][0]: plan.listing(target, self.name)}
        return {
            name: plan.listing(target, self.name, plan.days_between(start, end))
            for name, (start, end) in windows.periods
        }

    def _check_frame(
        self, data, target, horizon, freq, test_start=None, test_end=None, windows=None, newest=None, shared=None
    ) -> None:
        """The frame contract of a run of this model (`_contract.check_index` on the days it can read, the day-lag time zone, the
        reserved names), once per (freq, read days, target, horizon) for the models of one pipeline run (`shared`, its
        `_RunChecks`)."""
        reach = 0 if newest is None else newest.reach
        # The days a fit can read go back by the largest member; an `"expanding"` one reads the whole frame, which `read_days`
        # can't bound, so the spacing checks cover it all.
        window = EXPANDING if EXPANDING in self._members else max(self._members)
        if windows is None:
            days = _contract.read_days(self._fit_start(test_start), test_end, window, horizon, reach)
        else:
            periods = [(self._fit_start(start), end) for _, (start, end) in windows.periods]
            days = _contract.read_ranges(periods, window, horizon, reach)

        def check() -> None:
            _contract.check_index(data, freq, days)
            _contract.check_timezone_with_day_lags(data)
            _contract.check_names(data, target, horizon)

        if shared is None:
            check()
        else:
            ranges = None if days is None else tuple(days) if isinstance(days, list) else (days,)
            shared.once(data, ("frame", freq, ranges, target, horizon), check)

    def _fit_start(self, start: Optional[str]) -> Optional[str]:
        """The first day a forecast issued from `start` on is fitted on: `start`, or with `refit` its anchor (the coarsest
        member's with `"auto"`, the oldest), from which a unit's rows are cut, so that the rows a run reads
        (`_contract.read_days`) go back from it."""
        if self.refit is None or start is None:
            return start
        try:
            return refit_anchor(datetime.date.fromisoformat(start), self._refit_block).isoformat()
        except (TypeError, ValueError):  # `read_days` says what it can't read
            return start

    def _fitted_days(self, days: Any) -> Any:
        """The day id each of these issue day ids is fitted on: itself, or with `refit` its anchor (a matching list, which
        reads this, has one int window, so one rule)."""
        if self.refit is None:
            return days
        ordinals = np.atleast_1d(np.asarray(days, dtype=np.int64)) + self._first_ordinal
        anchors = np.array(
            [refit_anchor(datetime.date.fromordinal(int(o)), self._refit_block).toordinal() for o in ordinals],
            dtype=np.int64,
        )
        anchors -= self._first_ordinal
        return int(anchors[0]) if np.ndim(days) == 0 else anchors

    def _plan_predictors(
        self,
        data: pd.DataFrame,
        target: str,
        horizon: int,
        freq: str,
        information_set: Optional["InformationSet"] = None,
        test_start: Optional[str] = None,
        test_end: Optional[str] = None,
        issue_days: Optional[Sequence[str]] = None,
        warn_unpublished: bool = True,
        availability: str = "raise",
        windows: Optional[RunWindows] = None,
        cut_rules: Optional["InformationSet"] = None,
        horizons: Optional[Sequence[int]] = None,
        weekdays: Optional[Sequence[int]] = None,
        stacklevel: int = 4,
        shared: Optional[_RunChecks] = None,
    ) -> Optional[PredictorPlan]:
        """The plan of a predictor function of `ctx` for this data and test period, or None for a model with fixed lists.

        `issue_days` plans these days instead of [test_start, test_end]: `verify` samples a few to learn the inputs.
        `windows` plans the days of a run with validation, once each and none between them; the function doesn't see them.
        `availability` is the level `ctx` answers at (see `epftoolbox2.models.context`). `cut_rules` is as in `run`.
        `horizons` are the horizons planned, every one from 1 to `horizon` (the largest) if not given. `weekdays` plans the days of
        those weekdays alone (a run's `issue_days`), not with `issue_days`, which are already the days to plan. `stacklevel` is
        that of the warning about a `published()` never True in one window (`warn_never_published_in`): 4 attributes it to the
        caller of the method that calls this one.
        """
        if self._ctx_fn is None:
            return None
        self._set_freq(freq)
        information_set, cut_rules = self._rules_for(data, information_set, cut_rules)
        if windows is not None:
            calendar_days = [datetime.date.fromisoformat(day) for day in windows.calendar_days()]
            days = listed_days(calendar_days, weekdays)
        elif issue_days is not None:
            days = calendar_days = [datetime.date.fromisoformat(day) for day in issue_days]
        elif test_start is None or test_end is None:
            raise ValueError(f"{self.name}: a predictor function of `ctx` needs the test period to plan its lists")
        else:
            calendar_days = _test_days(test_start, test_end)
            days = listed_days(calendar_days, weekdays)
        # Of every calendar day, as `run` reads them, so that the reach of a matching list's training days is that run's.
        rules = self._cut_rules(information_set, cut_rules)
        newest = self._newest_targets(data, target, horizon, freq, rules, calendar_days)
        self._check_frame(data, target, horizon, freq, test_start, test_end, windows, newest, shared)
        plan = build_plan(
            self._ctx_fn,
            data,
            days,
            horizon,
            freq,
            information_set,
            warn_unpublished,
            availability,
            # The model's int window, which a matching list plans its training days for; else the reach of every member.
            training_window=self._reach_window(data, calendar_days),
            newest_target=self.newest_target,
            reach=0 if newest is None else newest.reach,
            horizons=horizons,
            refit=self.refit,
            refit_rules=self._refit_rules,
            member_windows=self._members,
            known_only=self._known_only,
            trains=not self._fits_nothing,
            matching_refused=None
            if isinstance(self.training_window, int)
            else (
                f"{self.name}: train_on='matching' isn't supported yet with training_window={self.training_window!r}: the "
                "matching days, their counts and the resume checks are kept for one int window. Use an int training_window "
                "for this model, or train_on='all'."
            ),
        )
        if windows is not None and warn_unpublished and len(windows.periods) > 1:
            for name, (start, end) in windows.periods:
                warn_never_published_in(plan, name, plan.days_between(start, end), stacklevel=stacklevel)
        return plan

    def _check_plan_is_for(
        self,
        plan,
        data,
        horizon,
        freq,
        information_set,
        test_start,
        test_end,
        availability="raise",
        windows=None,
        newest=None,
        horizons=None,
        weekdays=None,
    ) -> None:
        """A plan answers for one function, frame and test period; on another run it would give wrong lists silently."""
        if plan.function is not self._ctx_fn:
            raise ValueError(f"{self.name}: this plan was built for another predictor function")
        problems = []
        if plan.data is not data:
            problems.append("data")
        planned_days = listed_days(self._days_of(test_start, test_end, windows), weekdays)
        if plan.issue_days != planned_days:
            problems.append("test period or issue days")
        if plan.horizon != horizon:
            problems.append("horizon")
        elif plan.horizons != (tuple(range(1, horizon + 1)) if horizons is None else tuple(horizons)):
            problems.append("horizons")
        if plan.freq != freq:
            problems.append("freq")
        if information_set is not None and not (
            plan.information_set is not None and plan.information_set._is_told_as(information_set)
        ):
            problems.append("information set")
        if information_set is not None and plan.availability != availability:
            problems.append("availability level")
        if plan.uses_matching and plan.training_window != self.training_window:
            problems.append("training window")
        if plan.newest_target != self.newest_target or (
            plan.uses_matching and plan.reach != (0 if newest is None else newest.reach)
        ):
            problems.append("newest target")
        if plan.refit != self.refit or (
            self.refit is not None and (plan.refit_rules, plan.member_windows) != (self._refit_rules, self._members)
        ):
            problems.append("refit")
        if problems:
            raise ValueError(f"{self.name}: this plan was built for another {', '.join(problems)}")

    def _plan_scalable_masks(
        self,
        plan: PredictorPlan,
        days: Tuple[int, Optional[int]] = (0, None),
        offset: Optional[int] = None,
        last: Optional[int] = None,
    ) -> Dict[Tuple[int, int, int], np.ndarray]:
        """(list id, period, horizon) -> which of the list's columns are scaled, for each list a planned forecast uses.

        All of them, pending or not, so a resumed run computes what a fresh one does. `days` is a (start, stop) slice of the
        plan's issue days, `offset` the day id of the first calendar day of the window they are in and `last` that of its last
        (the run's if not given), when masks are kept per window: what happens in another window then can't move them.

        Only planned keys count: what the function returns where the clock doesn't have the period on the issue day or the
        target day (`PredictorPlan.planned`) is no forecast's, so it decides no mask and a list returned only there gets none.
        A list's mask day is the window's first calendar day if the list is that of the window's first planned issue day of the
        (period, horizon), whatever that day's weekday, as a fixed list's is, else the first planned issue day that uses it. It
        is no later than any of the list's forecasts and depends on nothing after it: not on later issue days, their answers or
        the end of the test period. So a function returning one list on every issue day, or on Fridays alone in a run of
        Fridays, is identical to that fixed list. Issue days are the plan's, by date: with `issue_days` they aren't consecutive.
        A column with no value on the mask day is read again as `_scalable_mask` says.

        A model with a list of training windows has a mask per member, keyed (list id, period, horizon, member), each read with
        the member's window exactly as the model with that window alone reads it, so a member is that model to the bit.
        """
        offset = self._offset if offset is None else offset
        last = self._last_day if last is None else last
        day_ids = np.array([day.toordinal() - self._first_ordinal for day in plan.issue_days], dtype=np.int64)
        planned = plan.planned()
        masks = {}
        for (hour, hz), all_ids in plan.assignment.items():
            on_clock = planned[(hour, hz)][days[0] : days[1]]
            ids = all_ids[days[0] : days[1]][on_clock]
            ids_days = day_ids[days[0] : days[1]][on_clock]
            for list_id in np.unique(ids).tolist():
                first = offset if ids[0] == list_id else int(ids_days[np.argmax(ids == list_id)])
                for member in mask_members(self.training_window):
                    key = (list_id, hour, hz) if member is None else (list_id, hour, hz, member)
                    masks[key] = self._scalable_mask(hour, hz, list(plan.lists[list_id]), first, last, member)
        return masks

    def _scalable_mask(
        self, hour: int, hz: int, predictors: List[str], first: int, last: int, member: Any = None
    ) -> np.ndarray:
        """Which of `predictors` are scaled at (period `hour`, horizon `hz`), read from the training rows of day id `first`,
        the mask day, by `StandardScaler.get_scalable_mask`. The rows are those of the training window `member` (the model's one
        window if None), so a member of a list reads its mask as the model with that window alone does.

        A column with no value in those rows can't tell whether it is binary. It is read on the first calendar day d after
        `first`, up to `last`, whose training rows have a value in it, and the scan stops there: for every list, fixed or a
        function's, however often it is used, and over calendar days, not issue days, so that a run of Fridays reads it where a
        run of every day does. No forecast issued on D reads past D through it. The mask day is D or earlier. A forecast of the
        list with a finite training row has a value of the column in its own rows, so d <= D, and d is decided by the rows of
        the days up to d, dated d - 1 - h or earlier (d - 1 at the latest with `newest_target="published"`). A forecast issued
        before d has no value of the column in its rows, so no finite row, and is skipped whatever its mask says.
        """
        member = self._members[0] if member is None else member
        # The first day's mask and its columns without a value, once per run: a plain run reads them again for its manifest
        # (`_fixed_mask_digests`). Its frames and newest targets are fixed from `_load_periods` / `_use_periods` on.
        key = (hour, first, hz, tuple(predictors), member)
        known = self._first_day_masks.get(key)
        if known is None:
            known = self._first_day_masks[key] = self._first_day_mask(hour, first, hz, predictors, member)
        mask, without = known[0].copy(), known[1]
        if not len(without) or last <= first:
            return mask
        days = self._hour_days[hour]
        values = self._hour_data[hour][[predictors[i] for i in without]].to_numpy(dtype=np.float64)
        # The scan stops at the window's last day. That moves no forecast: one with a finite row finds d at its issue day or
        # before (d <= D <= last), and a column found only after `last` belongs to forecasts with no finite row, which are
        # skipped. It keeps the mask of a window from reading another window's days, and from the end of the data.
        for day in range(first + 1, last + 1):
            rows = values[training_rows(days, day, member_window(member, day), hz, self._newest_of(hour, day))]
            found = ~np.isnan(rows).all(axis=0)
            if found.any():
                mask[without[found]] = StandardScaler.get_scalable_mask(rows[:, found])
                without, values = without[~found], values[:, ~found]
                if not len(without):
                    break
        return mask

    def _first_day_mask(
        self, hour: int, day: int, hz: int, predictors: List[str], member: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(which of `predictors` are scaled, the places of those without a value) on the training rows of day id `day` at
        (period `hour`, horizon `hz`) with the window `member`: `StandardScaler.get_scalable_mask` of the rows and whether each
        column has no value there. Both judge each column on its own values alone, so in an engine chunk the verdict of a column
        that more than one of its models reads with this window and newest-target rule (`_MASK_READERS`) is kept per (period, rows)
        in the frames' memo (`_column_verdicts`) and read once: the verdicts of one read of the whole sample, to the bit."""
        readers = self._memo.get(_MASK_READERS) if _SHARED else None
        if readers is None:
            sample = self._training_sample(hour, day, hz, predictors, member)
            return StandardScaler.get_scalable_mask(sample), np.flatnonzero(np.isnan(sample).all(axis=0))
        verdicts = self._column_verdicts(hour, day, hz, predictors, member, readers)
        return (
            np.array([scaled for scaled, _ in verdicts], dtype=bool),
            np.flatnonzero(np.array([empty for _, empty in verdicts], dtype=bool)),
        )

    def _column_verdicts(
        self, hour: int, day: int, hz: int, predictors: List[str], member: Any, readers: set
    ) -> List[Tuple[bool, bool]]:
        """(scaled, without a value) of each of `predictors` on the training rows of the task (hour, hz, day) with the window
        `member`: from the frames' memo, keyed by the period, the rows and the column, for a column `readers` says another model
        reads too, else read. What is read is read in one take (`_training_sample`) and judged by
        `StandardScaler.get_scalable_mask`, and only the shared columns' verdicts are kept."""
        rows = training_rows(self._hour_days[hour], day, member_window(member, day), hz, self._newest_of(hour, day))
        at = (hour, rows.start, rows.stop)
        memo = self._memo
        names = list(dict.fromkeys(predictors))
        shared = {name for name in names if (member, self.newest_target, name) in readers}
        found = {name: memo[("mask", *at, name)] for name in shared if ("mask", *at, name) in memo}
        read = [name for name in names if name not in found]
        if read:
            sample = self._training_sample(hour, day, hz, read, member)
            scaled = StandardScaler.get_scalable_mask(sample)
            empty = np.isnan(sample).all(axis=0)
            for i, name in enumerate(read):
                found[name] = (bool(scaled[i]), bool(empty[i]))
                if name in shared:
                    memo[("mask", *at, name)] = found[name]
        return [found[name] for name in predictors]

    def _missing_test_rows(self, freq: str, days: Sequence[datetime.date]) -> List[Tuple[int, pd.Timestamp]]:
        """`_contract.missing_test_rows` of the run's frame on these days, once per (freq, days) for the models reading one set of
        period frames (the frames' memo): it reads the frame's whole index."""
        if not _SHARED:
            return _contract.missing_test_rows(self._data.index, freq, days)
        key = ("missing_test_rows", freq, tuple(days))
        found = self._memo.get(key)
        if found is None:
            found = self._memo[key] = _contract.missing_test_rows(self._data.index, freq, days)
        return list(found)

    def _load_periods(self, data: pd.DataFrame, used_columns: Sequence[str], horizon: int, target: str) -> _Periods:
        """Read `data` into the frames of the periods, whose rows the tasks are cut from, and return them: what
        `_prepare_run(periods=...)` takes for another model of this frame, target, horizon and freq that reads no other column."""
        self._first_day_masks.clear()
        self._memo = {}
        self._data = self._preprocess(data[list(used_columns)], horizon, target)
        self._first_ordinal = self._data.index[0].date().toordinal()
        for hour in range(self._periods_per_day):
            hour_df = self._data[self._data["hour"] == hour].copy()
            self._hour_data[hour] = hour_df
            self._hour_days[hour] = hour_df["day"].values
        return _Periods(
            source=data,
            target=target,
            horizon=horizon,
            freq=self._freq,
            columns=tuple(used_columns),
            data=self._data,
            first_ordinal=self._first_ordinal,
            hour_data={hour: self._hour_data[hour] for hour in range(self._periods_per_day)},
            hour_days={hour: self._hour_days[hour] for hour in range(self._periods_per_day)},
            memo=self._memo,
        )

    def _use_periods(
        self, periods: _Periods, data: pd.DataFrame, used_columns: Sequence[str], horizon: int, target: str
    ) -> None:
        """Take period frames another model read (`_load_periods`) as this run's, as `_load_periods` would leave them: they
        must be of this frame (the same object), target, largest horizon and freq, and hold every column of `used_columns`. The
        frames are shared, read only: the model keeps its own dicts of them, which `_cleanup` empties."""
        problems = [
            what
            for what, differs in (
                ("frame", periods.source is not data),
                ("target", periods.target != target),
                ("horizon", periods.horizon != horizon),
                ("freq", periods.freq != self._freq),
            )
            if differs
        ]
        missing = [column for column in used_columns if column not in periods.columns]
        if problems or missing:
            raise ValueError(
                f"{self.name}: these period frames were read for another {', '.join(problems)}"
                if problems
                else f"{self.name}: these period frames don't hold {missing}"
            )
        self._first_day_masks.clear()
        self._memo = periods.memo
        self._data = periods.data
        self._first_ordinal = periods.first_ordinal
        self._hour_data.update(periods.hour_data)
        self._hour_days.update(periods.hour_days)

    def _grid_start(self, plan: PredictorPlan) -> int:
        """The day id of the first day of `plan.day_lists`, which may be before the frame's."""
        return plan.first_grid_day.toordinal() - self._first_ordinal

    @staticmethod
    def _matching_lists(plan: PredictorPlan) -> Dict[str, int]:
        """The hash of each list with `train_on="matching"` -> how many predictors it has."""
        return {plan.hashes[list_id]: len(plan.lists[list_id]) for list_id in sorted(plan.matching_ids)}

    def _matching_days_of(self, plan: PredictorPlan, period: int, horizon: int, run_date: str, list_id: int) -> str:
        """The record's `matching_days` of a forecast: the worker's own cut and filter, on the rows the worker has."""
        day = self._fitted_days(datetime.date.fromisoformat(run_date).toordinal() - self._first_ordinal)
        rows = training_row_days(
            self._hour_days[period], day, self.training_window, horizon, self._newest_of(period, day)
        )
        lists = plan.day_lists[(period, horizon)]
        return matching_digest(rows[matching_rows(rows, lists, self._grid_start(plan), list_id)], self._first_ordinal)

    def _matching_day_counts(
        self, plan: PredictorPlan, target: str, absent: Iterable[Tuple[int, int]] = ()
    ) -> Dict[Tuple[int, int], np.ndarray]:
        """(period, horizon) of a matching forecast -> the days each issue day's forecast would train on, before any fit, -1
        if it isn't one of a matching list, isn't planned or has no row to forecast from. They are what its record's `training_days`
        will say, so after dropping rows with a missing value; a list holding a column the frame lacks can't say, and keeps -1.

        `absent` has (period, date ordinal) of what the run skips for lack of a row.
        """
        absent = set(absent)
        # The days the forecasts are fitted on: the issue days, or with `refit` their anchors.
        issue_days = self._fitted_days(
            np.array([day.toordinal() - self._first_ordinal for day in plan.issue_days], dtype=np.int64)
        )
        start = self._grid_start(plan)
        finite: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        counts: Dict[Tuple[int, int], np.ndarray] = {}
        for (period, horizon), lists in plan.day_lists.items():
            ids = plan.assignment[(period, horizon)]
            frame = self._hour_data[period]
            days = self._hour_days[period]
            on_grid = (days >= start) & (days < start + len(lists))
            row_lists = np.full(len(days), NOT_PLANNED, dtype=np.int32)
            row_lists[on_grid] = lists[days[on_grid] - start]
            finite_y = np.isfinite(frame[f"{target}_d+{horizon}"].to_numpy(dtype=np.float64))
            # The rows of this period dated in the span of each issue day.
            if self._newest is None:
                first_day, last_day = training_span(issue_days, self.training_window, horizon)
            else:
                newest = self._newest_of(period, issue_days)
                first_day, last_day = training_span(issue_days, self.training_window, horizon, newest)
            first_row = np.searchsorted(days, first_day, side="left")
            last_row = np.searchsorted(days, last_day, side="right")
            out = counts[(period, horizon)] = np.full(len(ids), -1, dtype=np.int64)
            for list_id in plan.matching_ids.intersection(np.unique(ids).tolist()):
                key = (period, list_id)
                if key not in finite:
                    names = list(plan.lists[list_id])
                    finite[key] = (
                        np.isfinite(frame[names].to_numpy(dtype=np.float64)).all(axis=1)
                        if set(names) <= set(frame.columns)
                        else None
                    )
                if finite[key] is None:
                    continue
                kept = (row_lists == list_id) & finite_y & finite[key]
                # A doubled autumn row counts once.
                new_day = kept.copy()
                new_day[1:] &= ~((days[1:] == days[:-1]) & kept[:-1])
                total = np.concatenate(([0], np.cumsum(new_day)))
                on = ids == list_id
                out[on] = total[last_row[on]] - total[first_row[on]]
            if absent:
                out[[(period, day.toordinal()) in absent for day in plan.issue_days]] = -1
        calendar = IssueCalendar(plan.freq, plan.data.index.tz, plan.horizons)
        for period, horizon, position in calendar.unplanned(plan.issue_days):
            if (period, horizon) in counts:
                counts[(period, horizon)][position] = -1
        return counts

    @staticmethod
    def _matching_uses(
        plan: PredictorPlan, counts: Dict[Tuple[int, int], np.ndarray]
    ) -> List[Tuple[str, int, int, int]]:
        """(list hash, period, horizon, days it trains on) of each forecast of a matching list that will have a fit."""
        uses = []
        for (period, horizon), days in counts.items():
            fitted = days > 0
            ids = plan.assignment[(period, horizon)][fitted]
            uses.extend(
                (plan.hashes[list_id], period, horizon, count)
                for list_id, count in zip(ids.tolist(), days[fitted].tolist())
            )
        return uses

    def _stored_forecast_lookup(
        self,
        plan: Optional[PredictorPlan],
        masks: Dict,
        windows: Optional[RunWindows] = None,
        weekdays: Optional[Sequence[int]] = None,
    ) -> Callable[[int, int, str], Optional[PlannedForecast]]:
        """What a fresh run would give a stored forecast's key, or None if it isn't planned, as on a weekday `weekdays` doesn't
        list. `masks` are per window in a run with windows. With `refit` that is its anchor and no mask digest: a unit reads its
        mask from its own rows, as each fit does under the "fit" rule, which has neither. A model with a list of training
        windows has a digest per member (`member_masks`)."""
        by_window = {TEST: masks} if windows is None else masks
        digests = {
            window: {key: mask_digest(mask) for key, mask in window_masks.items()}
            for window, window_masks in by_window.items()
        }
        members = mask_members(self.training_window)

        def lookup(period: int, horizon: int, run_date: str) -> Optional[PlannedForecast]:
            window = TEST if windows is None else windows.window_of(run_date)
            if window is None or (weekdays is not None and not listed_days([run_date], weekdays)):
                return None
            list_id = None if plan is None else plan.list_id_of(period, horizon, run_date)
            key = (period, horizon) if plan is None else (list_id, period, horizon)
            each = [digests[window].get(key if member is None else (*key, member)) for member in members]
            digest = each[0]
            # The coarsest member's anchor with "auto": what a record holds (`_worker._run_block`).
            anchor = None if self.refit is None else refit_anchor(run_date, self._refit_block).isoformat()
            # No digest is an unplanned key, unless every fit reads its mask from its own rows: then a list the plan has no id for
            # on this day is.
            if digest is None and (
                (anchor is None and not self._masks_from_fits) or (plan is not None and list_id is None)
            ):
                return None
            matching = plan is not None and plan.train_on[list_id] == TRAIN_ON_MATCHING
            return PlannedForecast(
                None if plan is None else plan.hashes[list_id],
                digest if members == (None,) else None,
                mask_key(window, period, horizon),
                None if windows is None else window,
                self._matching_days_of(plan, period, horizon, run_date, list_id) if matching else None,
                anchor,
                ()
                if members == (None,) or digest is None
                else tuple((mask_key(window, period, horizon, member), found) for member, found in zip(members, each)),
            )

        return lookup

    def _executor_config(self) -> tuple:
        """(threads per process, processes) from THREADS_PER_PROCESS and MAX_PROCESSES.

        Defaults: one task thread per process and one process per usable CPU. Threads in one process share its GIL
        (on, unless a free-threaded build runs with PYTHON_GIL=0), so they are slower than as many processes.
        """
        threads = count_from_env("THREADS_PER_PROCESS") or 1
        return threads, count_from_env("MAX_PROCESSES") or max(1, _usable_cpu_count() // threads)

    def _workers_need(self) -> Tuple[str, ...]:
        """What the fits do that a forked worker may be unable to, after what this process did (`_fork_check`): `"cuda"`, to use
        a GPU, and `"autograd"`, to train with torch. Nothing here."""
        return ()

    def _cleanup(self) -> None:
        self._release()
        gc.collect()

    def _release(self) -> None:
        """Let go of the run's frames and newest targets (`_cleanup` without its `gc.collect()`, which an engine group runs
        once for all its models)."""
        self._data = None
        self._newest = None
        self._hour_data.clear()
        self._hour_days.clear()
        self._first_day_masks.clear()
        self._memo = {}

    def _preprocess(self, data: pd.DataFrame, horizon: int, target: str) -> pd.DataFrame:
        # The worker finds a period's rows by their date and takes the last of a date, so rows must be in time order.
        # Duplicates and reserved column names were rejected by _check_inputs.
        data = data.sort_index()
        new_cols = {}
        for h in range(1, horizon + 1):
            # Use calendar-day shifts (not elapsed 24h) to keep local wall-clock alignment across DST.
            future_idx = self._shift_index_by_calendar_days(data.index, h)
            aligned = data[target].reindex(future_idx)
            aligned.index = data.index
            new_cols[f"{target}_d+{h}"] = aligned

        # Build day ids from local calendar dates to avoid DST-induced day duplication.
        local_dates = pd.Series(data.index.date, index=data.index)
        base_ordinal = local_dates.iloc[0].toordinal()
        day_ids = local_dates.map(lambda d: d.toordinal() - base_ordinal).astype(np.int64)
        new_cols["day"] = day_ids

        new_cols["hour"] = pd.Series(self._compute_period_index(data.index), index=data.index)
        return pd.concat([data, pd.DataFrame(new_cols)], axis=1)

    def _shift_index_by_calendar_days(self, index: pd.DatetimeIndex, days: int) -> pd.DatetimeIndex:
        # Same wall-clock time `days` local calendar days later, NaT on the hour skipped in spring. A target
        # landing on the hour repeated in autumn from a day where that hour occurs once stays NaT (one row
        # per horizon per year): which of the two prices is "the" target is undefined, and a mean of them would
        # be an actual no market ever cleared. `aggregate()` drops that day for it, and nothing else depends on it.
        if is_utc_index(index):
            warnings.warn(
                "The model's data has a UTC index, so its days and hours are UTC ones, not local market days, and "
                "day-lag columns built in local time won't line up with the targets around DST. Keep the market's "
                "time zone (e.g. after reading a CSV: df.index = pd.to_datetime(df.index, utc=True).tz_convert(zone)).",
                UserWarning,
                stacklevel=3,
            )
        return shift_calendar_days(index, days, ambiguous="NaT")

    def _compute_period_index(self, index: pd.DatetimeIndex) -> np.ndarray:
        return _contract.period_index(index, self._freq)

    def _build_hour_arrays(self, horizon: int) -> Dict[int, Dict]:
        # Only the predictors the model uses are converted to float and sent to the workers.
        return hour_arrays_of(
            self._hour_data, self._hour_days, self._target, horizon, self._used_predictors, self._periods_per_day
        )

    def _precompute_scalable_masks(
        self, horizons: Sequence[int], offset: Optional[int] = None, last: Optional[int] = None
    ) -> Dict[Tuple[int, int], np.ndarray]:
        """(period, horizon) -> which of a fixed list's columns are scaled, for each horizon planned, read on the window's first
        calendar day `offset` (a column with no value there as `_scalable_mask` says, up to `last`, the window's last). With a list
        of training windows, (period, horizon, member) -> each member's."""
        offset = self._offset if offset is None else offset
        last = self._last_day if last is None else last
        return {
            (hour, hz) if member is None else (hour, hz, member): self._scalable_mask(
                hour, hz, self._expand_predictors(hz, hour=hour), offset, last, member
            )
            for hour in range(self._periods_per_day)
            for hz in horizons
            for member in mask_members(self.training_window)
        }

    def _training_sample(self, hour: int, day: int, hz: int, predictors: List[str], member: Any = None) -> np.ndarray:
        """The training rows of the task (hour, hz, day) in these columns, before dropping missing values, with the training
        window `member` (the model's one window if None)."""
        window = member_window(self._members[0] if member is None else member, day)
        rows = training_rows(self._hour_days[hour], day, window, hz, self._newest_of(hour, day))
        frame = self._hour_data[hour]
        if frame.columns.is_unique:
            # Rows and columns in one take: the frame may hold an engine group's union of columns, which a take of the rows
            # first would copy whole. The same values.
            at = frame.columns.get_indexer(predictors)
            if (at >= 0).all():
                return frame.iloc[rows, at].to_numpy(dtype=np.float64)
        return frame.iloc[rows][predictors].to_numpy(dtype=np.float64)

    def _precompute_expanded_predictors(self, horizons: Sequence[int]) -> Dict[Tuple[int, int], List[str]]:
        """(period, horizon) -> a fixed list's names, `{horizon}` and callables expanded, for each horizon planned."""
        return {
            (hour, hz): self._expand_predictors(hz, hour=hour)
            for hour in range(self._periods_per_day)
            for hz in horizons
        }

    def _expand_predictors(self, horizon: int, hour: int = 0) -> List[str]:
        result = []
        if self._predictors_fn is not None:
            try:
                n_params = len(inspect.signature(self._predictors_fn).parameters)
            except (ValueError, TypeError):
                n_params = 1
            predictors = self._predictors_fn(horizon, hour) if n_params >= 2 else self._predictors_fn(horizon)
        else:
            predictors = self.predictors
        for col in predictors:
            if callable(col):
                try:
                    n_params = len(inspect.signature(col).parameters)
                except (ValueError, TypeError):
                    n_params = 1
                result.append(col(horizon, hour) if n_params >= 2 else col(horizon))
            elif "{horizon}" in str(col):
                result.append(str(col).replace("{horizon}", str(horizon)))
            else:
                result.append(col)
        return result

    @abstractmethod
    def _fit_predict(self, train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> Tuple[float, list]:
        pass

    def _fit_model(self, train_x: np.ndarray, train_y: np.ndarray) -> Any:
        """Fit on standardised data and return the fit, which `_predict_fitted` forecasts from: the seam of `refit`.

        A model that keeps nothing between fits implements both, and its `_predict_fitted(_fit_model(x, y), test_x)` is
        `_fit_predict(x, y, test_x)` to the bit. A model with `_fit_predict` alone runs with `refit=None` only."""
        raise NotImplementedError(f"{type(self).__name__} has no _fit_model: it runs with refit=None only")

    def _predict_fitted(self, fitted: Any, test_x: np.ndarray) -> Tuple[float, list]:
        """The forecast of the one standardised row `test_x` from `fitted`, and its coefficients, as `_fit_predict` returns
        them. Called once per forecast, never on several rows at once: a product of a block of rows can differ from that of one
        row in the last bits, and a forecast must not depend on which others share its fit."""
        raise NotImplementedError(f"{type(self).__name__} has no _predict_fitted: it runs with refit=None only")

    # -- stored fits (`models._fits`) ---------------------------------------------------------------------------

    def _fit_state(self, fitted: Any) -> Dict[str, np.ndarray]:
        """A fit of `_fit_model` (or of `_fit_stats`, in an engine group) as arrays, which `numpy.savez` writes and reads back
        without pickle, so that `_predict_fitted(_from_state(state), row)` is `_predict_fitted(fitted, row)` to the bit. A class
        stores fits only if the class that defines `_fit_model` and `_predict_fitted` defines this and `_from_state` too
        (`models._fits.stores_fits`); a family that brings no format of its own fits at serve time."""
        raise NotImplementedError(f"{type(self).__name__} has no _fit_state: its fits aren't stored")

    def _from_state(self, state: Mapping[str, np.ndarray]) -> Any:
        """The fit `_fit_state` stored, built back (see `_fit_state`)."""
        raise NotImplementedError(f"{type(self).__name__} has no _from_state: its fits aren't stored")

    def _fit_days(self, x: np.ndarray, y: np.ndarray, y_mask: np.ndarray) -> Any:
        """The fit of a day unit (`_unit_kind = "day"`, `models._units`): `x` (dates, inputs) the scaled day-level inputs of its
        training dates, `y` (dates, P) the targets of the P periods of each date's target day through each period's Invariant
        (`scalers.target.MultiTargetAsinh`), or as they are with `target_transform = "none"`, NaN where `y_mask` is False (a
        slot the clock skips, the repeated autumn hour, a missing value, a target not yet published by the issue time).
        Returns the fit `_predict_days` reads."""
        raise NotImplementedError(f"{type(self).__name__} has no _fit_days: it fits no day units")

    def _predict_days(self, fitted: Any, rows: np.ndarray) -> np.ndarray:
        """The forecasts of a day unit's call, (rows, P) in the transformed target units, from `fitted` (`_fit_days`) and the
        scaled inputs `rows` (rows, inputs): the issue dates of every day of the unit's block the frame has, padded to the rule's
        nominal length with copies of the first. A row's forecasts must not depend on the call's other rows. A fit of several
        members (seeds) may return (members, rows, P): a forecast is then their mean in target units, each member mapped back
        with its period's Invariant first (`_worker._fit_day_unit`; as it is with `target_transform = "none"`)."""
        raise NotImplementedError(f"{type(self).__name__} has no _predict_days: it fits no day units")
