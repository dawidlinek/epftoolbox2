"""`ShapeModel`: the within-hour shape of a 15-minute target on top of a stored hourly forecast (step 7f).

The resolution study's best structure, B24_dyn (`epftoolbox2-research/resolution/REPORT.md`, R1: 24 hourly models plus a model of
each quarter-hour's deviation from its hour's mean, tied with 96 per-quarter-hour models at a quarter of the fits), as two
ordinary pipelines and this model. The hourly pipeline runs first and stores its forecasts; a `ForecastSource` reads them into the
15-minute frame (a chained column, step 7a), where `ResampleTransformer` steps each hour's value over its quarter-hours. A
ShapeModel in a 15-minute run then:

- trains its learner on y - ȳ: each training row's target minus the mean of the target over the quarter-hours of its hour on its
  target date (an auxiliary target built in `_preprocess` by the same calendar shift as the targets, so it holds nothing the
  training cut excludes; NaN unless the hour has every quarter-hour with a value, and then the row drops);
- drops a training row whose target date isn't natively 15-minute: `native="distinct"` keeps a date where some hour has 4
  quarter-hours with values that aren't all equal (a step-filled hourly date has 4 equal ones in every hour), `native="YYYY-MM-DD"`
  keeps the dates from that one on (the study's "shape model on 15-minute days only", which avoided the shape dilution of a
  step-filled history). A fit whose window reaches before the first native date would train on the few native days inside
  it: it is skipped as `too_few_native_days` unless it has `min_native_days` of them (by default its window's length, so
  none of an int window is missing), decided before any fit, and a warning names its issue days;
- forecasts the issue row's `base` value plus the learner's forecast. Both go through the per-row target seam
  (`models._row_target.offset_config`: the offset is ȳ on a training row and `base` on the issue row);
- warns where `base` isn't a chained column (`InformationSet.chained_of`, registered by `with_source_rules`): the audit found the
  study trained B24_dyn on actual hourly ramps and served forecast ones; regressors built from a chained base are out-of-sample
  forecasts on the training rows and on the issue row alike.

- trains, as an opt-in (`train_ramps="actual"`), on the actual ramps: where a training row's regressor is the base (or the base lagged
  by hours or minutes), it holds the target's actual hour mean in its place, as the study's B24_dyn was fitted, while the issue row
  keeps the base's own forecast. The default, `"forecast"`, reads one column on both, so train equals serve.

The learner is any model that fits, of period or pooled units, with a list of predictor names (the shape regressors: the hourly
ramp from the chained base by hour lags, within-hour deviations of 15-minute forecasts from `PeriodStatsTransformer`). Its
`training_window`, `refit`, `refit_from`, `scaler`, `newest_target` and `binary_mask` are the ShapeModel's: properties that read the learner. A
learner with no predictors and an intercept forecasts the per-slot mean deviation over its window (B24_static); `LEARModel([],
scaler="standard")` is one (LEAR forecasts the training mean of a fit of no column).

With `newest_target="published"` the newest target of each period is the oldest of its hour's periods (a quarter-hour's deviation
reads every quarter-hour of its hour), and with `native="distinct"` the oldest of its target date's periods (the flag reads every
hour of the date): a training row never reads a target its rule doesn't call known by the issue time.

The records are the target's (`actual` the quarter-hour's), on the keys of any 15-minute model of the run: the spring switch's
skipped hour has no row, the autumn switch's repeated hour no target there, so no training row, actual or forecast. They carry
the learner's coefficients. Not engine-capable, not poolable over zones (`PooledModel`), and no per-row target of its own or its
learner's in this step.
"""

import datetime
import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._date_utils import shift_calendar_days
from ..data.transformers.period_stats import hour_starts
from ..results.store import outside_stacklevel
from . import _chained, _contract, _row_target
from ._calendar import (
    EXPANDING,
    NewestTargets,
    listed_days,
    member_window,
    periods_per_day,
    refit_anchor,
    training_span,
)
from ._history import reads_history
from ._units import DAY, PER_PERIOD, PERIOD, unit_kind
from .base import BaseModel, _without_repeats, hour_arrays_of

# `native`: a target date is native when some hour of it has quarter-hours that aren't all equal.
NATIVE_DISTINCT = "distinct"
# The run frequency a ShapeModel forecasts at, and the period its shape is taken over.
SHAPE_FREQ = "15min"
_PERIODS = {pd.Timedelta(hours=1): "1h"}
# A forecast whose fit has fewer native target dates than `min_native_days` (its window's length by default): decided before any
# fit (`ShapeModel._execute`).
SKIP_TOO_FEW_NATIVE_DAYS = "too_few_native_days"
_EPOCH_ORDINAL = datetime.date(1970, 1, 1).toordinal()
# `train_ramps`: a training row's regressors are the base's forecasts (train equals serve), or the actual hourly values in their place.
TRAIN_RAMPS = ("forecast", "actual")
_RAMP_SHIFTS = re.compile(r"(?:_(?:h|min|s)[+-]\d+)+")
_RAMP_SHIFT = re.compile(r"_(h|min|s)([+-])(\d+)")
_SHIFT_UNITS = {"h": pd.Timedelta(hours=1), "min": pd.Timedelta(minutes=1), "s": pd.Timedelta(seconds=1)}


def hour_mean_column(target: str, horizon: int) -> str:
    """The period frames' auxiliary column of the target's hour mean at `horizon` (the mean over the quarter-hours of the hour
    of `{target}_d+{horizon}`, on its target date). Internal: no transformer makes such a name, and the run refuses a frame
    column of it."""
    return f"{target}_d+{horizon}~hour_mean"


def actual_column(predictor: str, horizon: int) -> str:
    """The period frames' auxiliary column a training row's regressor `predictor` (a name expanded for `horizon`) is read from
    under `train_ramps="actual"`: the target's actual hour mean at the same lag. Internal, as `hour_mean_column`."""
    return f"{predictor}~actual{horizon}"


def ramp_lag(predictor: str, base: str) -> Optional[pd.Timedelta]:
    """How far back in elapsed time the regressor `predictor` reads the base column `base` (both expanded for a horizon): zero
    for the base itself, the sum of the lags of `base_h-1` and the like, None for a column that isn't the base or a lag of it.
    A lead (`base_h+1`) raises: its actual twin would be a value after the row's own target hour, which may not be known yet."""
    if not predictor.startswith(base):
        return None
    rest = predictor[len(base) :]
    if not rest:
        return pd.Timedelta(0)
    if not _RAMP_SHIFTS.fullmatch(rest):
        return None
    total = pd.Timedelta(0)
    for unit, sign, n in _RAMP_SHIFT.findall(rest):
        if sign == "+":
            raise ValueError(
                f"{predictor!r} reads the base {base!r} ahead, so its actual twin would read an hour after the training "
                "row's target: train_ramps='actual' takes the base and its lags (`_h-1`) only"
            )
        total += int(n) * _SHIFT_UNITS[unit]
    return total


def native_column(target: str, horizon: int) -> str:
    """The period frames' auxiliary 0/1 column of whether the target date of `{target}_d+{horizon}` is native (`native`)."""
    return f"{target}_d+{horizon}~native"


def hour_means(target: pd.Series, slots: int) -> np.ndarray:
    """Each row's mean of `target` over the slots of its hour (`PeriodStatsTransformer`'s `_hour_mean`, the same groups and the
    same sums): NaN unless all `slots` of the hour have a row with a value. Hours of the local clock, each occurrence of the
    repeated autumn hour on its own (`hour_starts`)."""
    keys = hour_starts(target.index)
    values = pd.DataFrame({"value": target.to_numpy(dtype=np.float64)})
    groups = values.groupby(keys)
    complete = groups.count().eq(slots)
    return groups.mean().where(complete).reindex(keys)["value"].to_numpy()


def distinct_dates(target: pd.Series, slots: int) -> np.ndarray:
    """Whether each row's local date has an hour of `slots` quarter-hours with values that aren't all equal (`native="distinct"`):
    False on a date whose every hour is step-filled from one hourly value, or has a slot missing."""
    index = target.index
    keys = hour_starts(index)
    values = pd.Series(target.to_numpy(dtype=np.float64))
    groups = values.groupby(keys)
    distinct = groups.count().eq(slots) & groups.max().ne(groups.min())
    wall = index.tz_localize(None) if index.tz is not None else index
    dates = np.asarray(wall.normalize().asi8)
    by_date = pd.Series(distinct.reindex(keys).to_numpy(dtype=bool)).groupby(dates).any()
    return by_date.reindex(dates).to_numpy(dtype=bool)


def _checked_native(value: Any, where: str) -> str:
    """`native` as kept: `"distinct"`, or a date as its ISO text (a YAML file writes it so)."""
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        return value.isoformat()
    if value == NATIVE_DISTINCT:
        return NATIVE_DISTINCT
    if isinstance(value, str):
        try:
            return datetime.date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    raise ValueError(
        f"{where}: native is 'distinct' (a date counts where some hour has quarter-hours that aren't all equal) or the first "
        f"natively 15-minute date, such as '2025-10-01', got {value!r}"
    )


def _checked_period(value: Any, where: str) -> str:
    try:
        length = pd.Timedelta(value) if isinstance(value, str) else None
    except (TypeError, ValueError):
        length = None
    if length not in _PERIODS:
        raise ValueError(
            f"{where}: period is '1h', the hour whose quarter-hours the shape is taken over, got {value!r}"
        )
    return _PERIODS[length]


def _checked_min_native_days(value: Any, where: str) -> Optional[int]:
    """`min_native_days` as kept: None (each window's own length), or a whole number of days from 0."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(
            f"{where}: min_native_days is the fewest native days a fit may train on, a whole number from 0, or None for "
            f"each training window's own length, got {value!r}"
        )
    return int(value)


def _checked_train_ramps(value: Any, where: str) -> str:
    if value not in TRAIN_RAMPS:
        raise ValueError(
            f"{where}: train_ramps is 'forecast' (a training row reads the base's forecast, as the issue row does) or 'actual' "
            f"(its regressors that read the base hold the actual hourly values instead), got {value!r}"
        )
    return value


def _checked_base(value: Any, where: str) -> str:
    if value is None:
        raise ValueError(f"{where}: base names the column of the hourly forecast, such as 'price_1h_fc_d+{{horizon}}'")
    return _row_target.check_column("base", value)


class ShapeModel(BaseModel):
    """A stored hourly forecast plus a learner's forecast of each quarter-hour's deviation from its hour's mean (see the module
    docstring).

    Args:
        base: The column of the hourly forecast, on every quarter-hour of its hour (`{horizon}` allowed): a chained column, such
            as `price_1h_fc_d+{horizon}` from a `ForecastSource` stepped over the quarter-hours by `ResampleTransformer` and
            lagged by `LagTransformer`. Read on the issue row only: the forecast is its value plus the learner's.
        learner: The model of the deviation, such as `OLSModel(shape_regressors, training_window=182, fit_intercept=True)`: its
            estimator, predictors (a list of names), training window, refit rule, scaler, newest target and binary-column rule.
        period: The period whose mean the shape is taken from: "1h".
        native: Which target dates train: "distinct" (a date where some hour has quarter-hours that aren't all equal, so not a
            step-filled hourly one) or the first natively 15-minute date, such as "2025-10-01".
        min_native_days: The fewest native target dates a fit may train on, counted in its window from the first native date
            on: a forecast whose fit (any window's, with a list) has fewer is skipped as `too_few_native_days`. None, the
            default, is each window's own length (an `"expanding"` one has no minimum); 0 skips nothing.
        train_ramps: What a training row's regressors that read the base (`base` itself, or lagged by hours or minutes, such as the
            hourly ramp `price_1h_fc_d+{horizon}_h-1`) hold. "forecast", the default, the base's own forecast, so train equals
            serve. "actual" the target's actual hour mean at the same target hour and lag, as the resolution study fitted its
            B24_dyn: the learner then weighs the ramps that were real, and serves the issue row's forecast ones. A training row's
            hour mean is a target of its own fit, known by its cut, and so is the lagged one (a lag reads an older hour), so
            nothing unknown at the issue time is read; the issue row never reads one. Not for a pooled learner, and a regressor
            that leads the base (`_h+1`) is refused. The regressors that don't read the base are the same either way.
        name: The model's name, which names its results.
    """

    _engine_ok = False
    # A PooledModel fits its member's units over zones, without this model's offset.
    _pooled_ok = False
    # Read by `ModelPipeline._load_component`: the parameter that holds a model, saved as {class, params}.
    _NESTED_MODELS = ("learner",)
    _WRITTEN_WHEN_SET = {**BaseModel._WRITTEN_WHEN_SET, "min_native_days": None, "train_ramps": "forecast"}
    # `verify`'s probe runs pass their information set as `cut_rules` (`information_set._issue_day_forecasts`): the base's check
    # tells a chained column by it, and nothing numeric reads it.
    _cut_rules_in_probes = True

    def __init__(
        self,
        base: str,
        learner: BaseModel,
        *,
        period: str = "1h",
        native: Union[str, datetime.date] = NATIVE_DISTINCT,
        min_native_days: Optional[int] = None,
        train_ramps: str = "forecast",
        name: str = "Shape",
    ):
        self.name = name  # first: the checks below name the model
        self.learner = learner
        self.base = base
        self.period = period
        self.native = native
        self.min_native_days = min_native_days
        self.train_ramps = train_ramps
        self._first_native: Optional[int] = None  # the first native date's ordinal in the run's frame (`_preprocess`)
        self._check_target: Optional[str] = None  # the target of the last `_check_inputs`
        super().__init__(
            learner.predictors,
            learner.training_window,
            name,
            scaler=learner.scaler,
            newest_target=learner.newest_target,
            refit=learner.refit,
            binary_mask=learner.binary_mask,
            refit_from=learner.refit_from,
        )

    @property
    def _where(self) -> str:
        return f"ShapeModel({getattr(self, 'name', '?')!r})"

    def __setattr__(self, key, value):
        where = f"ShapeModel({getattr(self, 'name', '?')!r})"
        if key == "base":
            value = _checked_base(value, where)
        elif key == "learner":
            self._check_learner(value, where)
        elif key == "period":
            value = _checked_period(value, where)
        elif key == "native":
            value = _checked_native(value, where)
        elif key == "min_native_days":
            value = _checked_min_native_days(value, where)
        elif key == "train_ramps":
            value = _checked_train_ramps(value, where)
        elif key in _row_target.PARAMETERS and value is not None:
            raise ValueError(
                f"{where}: {key} (a per-row target) isn't supported on a ShapeModel in this step: its learner's target is "
                "already the target less its hour's mean, and its forecast the base's value plus the learner's"
            )
        super().__setattr__(key, value)

    @staticmethod
    def _check_learner(learner: Any, where: str) -> None:
        from .residual import ResidualModel  # it imports base, as this module does

        if not isinstance(learner, BaseModel) or isinstance(learner, (ShapeModel, ResidualModel)):
            raise TypeError(
                f"{where}: learner must be a model that fits, such as OLSModel(...), got {type(learner).__name__}"
            )
        if learner._fits_nothing:
            raise ValueError(f"{where}: {type(learner).__name__} fits nothing, so it can't learn the within-hour shape")
        if (
            learner._ctx_fn is not None
            or learner._predictors_fn is not None
            or not all(isinstance(name, str) for name in learner.predictors)
        ):
            raise ValueError(
                f"{where}: the learner's predictors must be a list of names in this step (with {{horizon}})"
            )
        if not getattr(type(learner), "_residual_learner_ok", True):
            raise ValueError(
                f"{where}: {type(learner).__name__} isn't supported as a learner in this step (the ShapeModel's pool doesn't "
                "pin torch's threads): use a linear model or a tree"
            )
        given = [key for key in _row_target.PARAMETERS if getattr(learner, key, None) is not None]
        if given:
            raise ValueError(
                f"{where}: the learner has {', '.join(given)} (a per-row target), which isn't supported in a ShapeModel in "
                "this step: the learner's target is the target less its hour's mean"
            )
        if unit_kind(learner) == DAY:
            raise ValueError(
                f"{where}: a learner of day units isn't supported in this step: its fit's targets aren't one row's, which "
                "the offset of each row needs. Use a per-period or pooled one"
            )
        if reads_history(learner):
            raise ValueError(
                f"{where}: a learner that reads series (`_history_spec`) isn't supported in this step: its fits read series, "
                "not the rows whose target the offset changes"
            )

    # -- what is the learner's ---------------------------------------------------------------------------------------------

    def _same_as_learner(self, key: str, value: Any, theirs: Any) -> None:
        if "learner" in vars(self) and value != theirs:
            raise ValueError(
                f"{self._where}: {key} is the learner's ({theirs!r}); set it on the learner, not to {value!r}"
            )

    @property
    def predictors(self) -> List[str]:
        """The learner's predictors."""
        return self.learner.predictors

    @predictors.setter
    def predictors(self, value: Any) -> None:
        self._same_as_learner("predictors", value, self.learner.predictors)

    @property
    def training_window(self) -> Any:
        """The learner's training window."""
        return self.learner.training_window

    @training_window.setter
    def training_window(self, value: Any) -> None:
        self._same_as_learner("training_window", value, self.learner.training_window)

    @property
    def _members(self) -> Tuple[Any, ...]:
        """The learner's training windows, each fitted on its own (`BaseModel.training_window`)."""
        return self.learner._members

    @_members.setter
    def _members(self, value: Any) -> None:
        self._same_as_learner("training windows", tuple(value), tuple(self.learner._members))

    @property
    def refit(self) -> Optional[str]:
        """The learner's refit rule."""
        return self.learner.refit

    @refit.setter
    def refit(self, value: Optional[str]) -> None:
        self._same_as_learner("refit", value, self.learner.refit)

    @property
    def refit_from(self) -> Optional[str]:
        """The date the learner's refit calendar counts from."""
        return self.learner.refit_from

    @refit_from.setter
    def refit_from(self, value: Optional[str]) -> None:
        self._same_as_learner("refit_from", value, self.learner.refit_from)

    @property
    def scaler(self) -> Any:
        """The learner's scaler."""
        return self.learner.scaler

    @scaler.setter
    def scaler(self, value: Any) -> None:
        self._same_as_learner("scaler", value, self.learner.scaler)

    @property
    def newest_target(self) -> str:
        """The learner's newest training target."""
        return self.learner.newest_target

    @newest_target.setter
    def newest_target(self, value: str) -> None:
        self._same_as_learner("newest_target", value, self.learner.newest_target)

    @property
    def binary_mask(self) -> Optional[str]:
        """The learner's binary-column rule."""
        return self.learner.binary_mask

    @binary_mask.setter
    def binary_mask(self, value: Optional[str]) -> None:
        self._same_as_learner("binary_mask", value, self.learner.binary_mask)

    @property
    def _unit_kind(self) -> str:
        """The learner's unit kind: a pooled learner's units hold every period's rows."""
        return unit_kind(self.learner)

    @property
    def target_transform(self) -> str:
        return getattr(self.learner, "target_transform", PER_PERIOD)

    @property
    def _card(self) -> Any:
        """The learner's card: its runtime packages are compared on resume."""
        return getattr(self.learner, "_card", None)

    def _runtime_fields(self) -> Dict[str, Any]:
        return self.learner._runtime_fields()

    def _executor_config(self) -> tuple:
        """The learner's: the run's pool fits the learner (a tree of `threads` threads per fit takes fewer processes)."""
        return self.learner._executor_config()

    def _preflight(self, seen: Optional[Dict] = None) -> List[Any]:
        return self.learner._preflight(seen)

    @property
    def _kernel_backend(self) -> Optional[str]:
        return self.learner._kernel_backend

    @property
    def block_predict(self) -> bool:
        """Whether a per-period learner predicts each refit block in one call (`_worker.block_calls` of the learner)."""
        from ._worker import block_calls

        return block_calls(self.learner)

    def _worker_model(self) -> Tuple[type, Dict]:
        """The learner's class and keyword arguments: the workers fit the learner's estimator on the deviations."""
        return type(self.learner), self.learner._model_kwargs

    # The estimator is the learner's: these are what `refit`'s checks ask one class to define (the workers rebuild the learner).
    def _fit_predict(self, train_x, train_y, test_x):
        return self.learner._fit_predict(train_x, train_y, test_x)

    def _fit_model(self, train_x, train_y):
        return self.learner._fit_model(train_x, train_y)

    def _predict_fitted(self, fitted, test_x):
        return self.learner._predict_fitted(fitted, test_x)

    def _predict_block(self, fitted, rows):
        return self.learner._predict_block(fitted, rows)

    @property
    def _model_kwargs(self) -> Dict[str, Any]:
        """What the manifest's `model_params` records besides the scaler: the base, the period, the native rule, the native
        minimum and the learner (its class and its own keyword arguments; its list, window, refit, newest target and mask rule
        are recorded as this model's)."""
        out = {
            "base": self.base,
            "period": self.period,
            "native": self.native,
            "min_native_days": self.min_native_days,
            "learner": {"class": type(self.learner).__name__, "params": dict(self.learner._model_kwargs)},
        }
        if self.train_ramps != "forecast":  # a key only when set, so a folder written before it still resumes
            out["train_ramps"] = self.train_ramps
        return out

    # -- the frame -----------------------------------------------------------------------------------------------------------

    def _set_freq(self, freq: str) -> None:
        if freq != SHAPE_FREQ:
            raise ValueError(
                f"{self._where}: a ShapeModel forecasts the within-hour shape of a 15-minute run (freq='15min'), got "
                f"freq={freq!r}. Run the hourly model in a pipeline of its own and chain its forecasts in"
            )
        super()._set_freq(freq)

    @property
    def _slots(self) -> int:
        """Quarter-hours of an hour: the periods of one hour's shape."""
        return periods_per_day(SHAPE_FREQ) // 24

    def _native_rows(self, target: pd.Series) -> np.ndarray:
        """Whether each row's local date is a native 15-minute date by `native`."""
        if self.native == NATIVE_DISTINCT:
            return distinct_dates(target, self._slots)
        index = target.index
        wall = index.tz_localize(None) if index.tz is not None else index
        return np.asarray(wall.normalize() >= pd.Timestamp(self.native))

    def _native_dates(self, target: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """(the local dates of the frame's rows as ordinals, whether each is native), one entry per distinct date, sorted."""
        index = target.index
        wall = index.tz_localize(None) if index.tz is not None else index
        ordinals = np.asarray(wall.normalize().asi8 // pd.Timedelta(days=1).value, dtype=np.int64) + _EPOCH_ORDINAL
        flags = pd.Series(self._native_rows(target)).groupby(ordinals).any()
        return flags.index.to_numpy(dtype=np.int64), flags.to_numpy(dtype=bool)

    def _first_native_of(self, target: pd.Series) -> Optional[int]:
        """The ordinal of the first native date: `native`'s date, or with `"distinct"` the frame's first such date (None if it
        has none)."""
        if self.native != NATIVE_DISTINCT:
            return datetime.date.fromisoformat(self.native).toordinal()
        ordinals, flags = self._native_dates(target)
        return int(ordinals[flags][0]) if flags.any() else None

    def _preprocess(self, data: pd.DataFrame, horizon: int, target: str) -> pd.DataFrame:
        """BaseModel's frame, with the auxiliary columns of each horizon h: the hour mean of `{target}_d+{h}` (`hour_mean_column`)
        and whether its target date is native (`native_column`, 1 or 0), each by the calendar shift that builds `{target}_d+{h}`
        (NaN where the target is: the slot skipped in spring, the repeated autumn hour from a day that has it once)."""
        out = super()._preprocess(data, horizon, target)
        index = out.index
        self._first_native = self._first_native_of(out[target])  # for the native minimum of each fit (`_execute`)
        means = pd.Series(hour_means(out[target], self._slots), index=index)
        native = pd.Series(self._native_rows(out[target]).astype(np.float64), index=index)
        columns = {}
        for h in range(1, horizon + 1):
            future = shift_calendar_days(index, h, ambiguous="NaT")
            for name, series in ((hour_mean_column(target, h), means), (native_column(target, h), native)):
                aligned = series.reindex(future)
                aligned.index = index
                columns[name] = aligned
        for h, twins in self._ramp_twins(horizon).items():
            actual = columns[hour_mean_column(target, h)]
            for twin, lag in twins.values():
                # The actual hour mean of the target hour, as `LagTransformer` lags the base: by elapsed time.
                shifted = actual if not lag else actual.reindex(index - lag)
                shifted.index = index
                columns[twin] = shifted
        return pd.concat([out, pd.DataFrame(columns)], axis=1)

    def _ramp_twins(self, horizon: int) -> Dict[int, Dict[str, Tuple[str, pd.Timedelta]]]:
        """Horizon -> {the learner's regressor expanded for it -> (its twin's column, the lag it reads the base at)} for every
        regressor that reads the base, under `train_ramps="actual"`; empty otherwise."""
        if self.train_ramps != "actual":
            return {}
        out: Dict[int, Dict[str, Tuple[str, pd.Timedelta]]] = {}
        for h in range(1, horizon + 1):
            base = _row_target.expand(self.base, h)
            for name in dict.fromkeys(_row_target.expand(p, h) for p in self.learner.predictors):
                lag = ramp_lag(name, base)
                if lag is not None:
                    out.setdefault(h, {})[name] = (actual_column(name, h), lag)
        return out

    # -- the native minimum ----------------------------------------------------------------------------------------------------

    def _native_shortfall(self, task: tuple, first_day: datetime.date) -> Tuple[bool, Optional[str]]:
        """(whether a fit of the forecast `task` has an int window reaching before the first native date, the skip outcome
        where a fit has fewer native target dates than it needs, else None). Each window's fit (from its anchor with `refit`)
        reads the rows of `training_span`, whose target dates from the first native date on are its native days."""
        period, hz, day_in_test = task
        issue = first_day + datetime.timedelta(days=day_in_test)
        first = self._first_native
        reaches, outcome = False, None
        for member, rule in zip(self._members, self._refit_rules):
            anchor = issue if rule is None else refit_anchor(issue, rule)
            day = anchor.toordinal() - self._first_ordinal
            newest = self._newest_of(period, day)
            low, high = training_span(day, member_window(member, day), hz, newest)
            low, high = low + hz + self._first_ordinal, high + hz + self._first_ordinal  # the target dates, as ordinals
            # From the first native date on, and from the frame's first row on: a target date no row is dated h days before
            # holds no training row.
            native = 0 if first is None else max(0, high - max(low, first, self._first_ordinal + hz) + 1)
            expanding = member == EXPANDING
            if not expanding and (first is None or low < first):
                reaches = True
            need = self.min_native_days if self.min_native_days is not None else (0 if expanding else int(member))
            if native < need and outcome is None:
                outcome = f"{SKIP_TOO_FEW_NATIVE_DAYS}: window {member}: {native} of {need} native days"
        return reaches, outcome

    def _execute(self, state: Any, sink: Any = None) -> None:
        """BaseModel's, less the forecasts a fit of which has fewer native target dates than `min_native_days`
        (`too_few_native_days`, decided before any fit and counted), with one warning naming the issue days whose fits reach
        before the first native date."""
        kept, reaching, skipped = [], set(), set()
        for task in state.tasks:
            reaches, outcome = self._native_shortfall(task, state.first_day)
            day = state.first_day + datetime.timedelta(days=task[2])
            if reaches:
                reaching.add(day)
            if outcome is None:
                kept.append(task)
            else:
                skipped.add(day)
                state.skip(task, outcome, f"period {task[0]}, horizon {task[1]}, run date {day}", state.store)
        state.tasks = kept
        if reaching:
            first = "none" if self._first_native is None else datetime.date.fromordinal(self._first_native).isoformat()
            what = (
                f"{len(skipped)} of them are skipped as {SKIP_TOO_FEW_NATIVE_DAYS} (min_native_days="
                f"{self.min_native_days!r}: {'each window' if self.min_native_days is None else 'that many days'})"
                if skipped
                else f"they train on at least min_native_days={self.min_native_days} native days, fewer than their window"
            )
            warnings.warn(
                f"{self.name}: on {len(reaching)} issue days, from {min(reaching)} to {max(reaching)}, a fit's training window "
                f"reaches before the first native 15-minute date ({first}), so it holds fewer native days than its length: "
                f"{what}. Start the test later, or give min_native_days= the fewest native days a fit may train on.",
                UserWarning,
                stacklevel=outside_stacklevel(),
            )
        super()._execute(state, sink)

    def _build_hour_arrays(self, horizon: int) -> Dict[int, Dict]:
        """The period arrays with the auxiliary columns of every horizon after the inputs: what the worker's offset reads."""
        extra = [
            name
            for h in range(1, horizon + 1)
            for name in (hour_mean_column(self._target, h), native_column(self._target, h))
        ]
        extra += [twin for twins in self._ramp_twins(horizon).values() for twin, _ in twins.values()]
        return hour_arrays_of(
            self._hour_data,
            self._hour_days,
            self._target,
            horizon,
            [*self._used_predictors, *extra],
            self._periods_per_day,
        )

    def _worker_inputs(self, state: Any, threads_per_process: int) -> Tuple[Dict, Dict]:
        """BaseModel's, with the offset (`models._row_target.offset_config`): on a training row the target's hour mean, on the
        issue row `base`; a training row whose target date isn't native drops."""
        expanded, config = super()._worker_inputs(state, threads_per_process)
        horizons = sorted(state.horizons)
        target = self._target
        config["row_target"] = _row_target.offset_config(
            {h: hour_mean_column(target, h) for h in horizons},
            {h: _row_target.expand(self.base, h) for h in horizons},
            {h: native_column(target, h) for h in horizons},
        )
        twins = self._ramp_twins(max(horizons))
        if twins:  # a training row's regressors that read the base: the actual hourly values (`_worker._training`)
            config["train_columns"] = {h: {name: twin for name, (twin, _) in twins[h].items()} for h in twins}
        return expanded, config

    def _newest_targets(
        self,
        data: pd.DataFrame,
        target: str,
        horizon: int,
        freq: str,
        rules: Any,
        issue_days: Optional[Sequence[datetime.date]],
    ) -> Optional[NewestTargets]:
        """BaseModel's newest targets (`newest_target="published"`), each period's the oldest of its hour's periods (the hour
        mean reads them all), or with `native="distinct"` of its target date's (the native flag reads every hour of the date)."""
        found = super()._newest_targets(data, target, horizon, freq, rules, issue_days)
        if found is None or not found.k.size:
            return found
        periods = found.k.shape[0]
        groups = (
            np.zeros(periods, dtype=np.int64) if self.native == NATIVE_DISTINCT else np.arange(periods) // self._slots
        )
        k = found.k.copy()
        for group in np.unique(groups):
            on = groups == group
            k[on] = found.k[on].min(axis=0)
        for lag in sorted({lag for twins in self._ramp_twins(horizon).values() for _, lag in twins.values() if lag}):
            k = self._capped_by_lag(k, lag)
        return NewestTargets(found.days, k)

    def _capped_by_lag(self, k: np.ndarray, lag: pd.Timedelta) -> np.ndarray:
        """`k` with each period also capped at what its lagged twin reads (`train_ramps="actual"`): the twin of a training row at
        period p, lagged by `lag`, is the actual hour mean of the hour(s) `lag` before p, whose periods may have another newest
        known target than p's when the target's rule changes over time (a 2-day delay until one date, 1 hour after). A row is
        kept only if every period the twin reads is known by the issue time, so each period takes the oldest `k` of the periods
        of the hours its twin reaches. A twin that reaches back across midnight reads the day before, whose target is one day
        older: that period's `k` counts one day later (`k + 1`)."""
        periods = k.shape[0]
        step = 1440 // periods
        minutes = int(lag / pd.Timedelta(minutes=1))
        out = k.copy()
        for p in range(periods):
            for edge in (p * step, p * step + step - 1):  # the first and the last minute the period's row holds
                reached = edge - minutes
                days_back, in_day = divmod(reached, 1440)
                hour_first = (in_day // 60) * 60 // step
                for q in range(hour_first, hour_first + 60 // step):
                    out[p] = np.minimum(out[p], k[q] - days_back)
        # The periods are the wall clock's, an elapsed lag on a clock-change day lands an hour off them, and that is covered only
        # while a later period's `k` is no newer than an earlier one's (every rule today): where it isn't, the oldest of the day.
        rising = (np.diff(k, axis=0) > 0).any(axis=0)
        return np.where(rising[None, :], np.minimum(out, k.min(axis=0)[None, :]), out)

    # -- the checks ----------------------------------------------------------------------------------------------------------

    def _why_short_fits(self) -> Optional[str]:
        """BaseModel's, or `min_native_days`: given, it says how few days a fit may train on, and a fit with fewer is skipped, so
        a frame that starts with the 15-minute history runs."""
        if self.min_native_days is not None:
            return f"min_native_days={self.min_native_days} is the fewest native days a fit may train on"
        return super()._why_short_fits()

    def _check_inputs(
        self,
        data: pd.DataFrame,
        target: str,
        horizon: int,
        freq: str,
        information_set: Any = None,
        test_start: Optional[str] = None,
        test_end: Optional[str] = None,
        plan: Any = None,
        availability: str = "raise",
        windows: Any = None,
        cut_rules: Any = None,
        horizons: Optional[Sequence[int]] = None,
        weekdays: Optional[Sequence[int]] = None,
        stacklevel: int = 4,
        shared: Any = None,
    ) -> Dict[Tuple[int, int], List[str]]:
        """The learner's lists as BaseModel checks a model's, then the base: a numeric frame column, an input the model reads
        (`_used_predictors`, what `verify` probes and the manifest hashes), judged by the information set on the issue row alone
        (no training row reads it), late-upstream-checked as a chained column (`models._chained`, without coverage: a missing
        base skips its forecast as `missing_test_predictors`), and a warning where it isn't a chained column."""
        if plan is not None:
            raise ValueError(f"{self.name}: the learner's predictors are a list; a ShapeModel takes no plan")
        # Again at the run: a learner changed after this model was built.
        self._check_learner(self.learner, self._where)
        self._check_train_ramps(horizon)
        self._check_target = target  # for the coverage of chained inputs (`_check_chained`)
        expanded = super()._check_inputs(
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
            stacklevel=stacklevel + 1,
            shared=shared,
        )
        planned = tuple(range(1, horizon + 1)) if horizons is None else tuple(horizons)
        bases = {
            (period, hz): [_row_target.expand(self.base, hz)]
            for period in range(self._periods_per_day)
            for hz in planned
        }
        names = list(dict.fromkeys(name for listed in bases.values() for name in listed))
        _contract.check_predictors(data, bases, target, horizon)
        # The target's actual hour mean on a later date (`{target}_hour_mean_d+k`) refused by name, as `_contract` refuses
        # `{target}_d+k` as a predictor: it is the learner's own training offset.
        lead = re.compile(rf"{re.escape(target)}_hour_mean_d\+[1-9]\d*")
        leads = [name for name in names if lead.fullmatch(name)]
        if leads:
            raise ValueError(
                f"{self.name}: the base {leads} is the actual hour mean of the target on a later date, the learner's own "
                "training offset: look-ahead. The base is the hourly model's forecast, such as a chained column"
            )
        internal = {
            name for h in range(1, horizon + 1) for name in (hour_mean_column(target, h), native_column(target, h))
        }
        clash = sorted(internal & {*self._used_predictors, *names, target})
        if clash:
            raise ValueError(
                f"{self.name}: {clash} are the ShapeModel's own auxiliary columns: rename the frame column"
            )
        self._used_predictors = list(dict.fromkeys([*self._used_predictors, *names]))
        issued = self._days_of(test_start, test_end, windows)
        found, by_window = self._judge_lists(
            bases,
            data,
            target,
            freq,
            information_set,
            test_start,
            test_end,
            availability,
            windows,
            weekdays,
            None,
            issued,
            check_target=False,
            issue_row_only=True,
        )
        if found is not None:
            self._availability_listing = _without_repeats(self._availability_listing, found)
            for window, rows in by_window.items():
                self._window_listings[window] = _without_repeats(self._window_listings.get(window, []), rows)
        self._check_base_chained(data, bases, names, information_set, cut_rules, availability, issued, weekdays)
        return expanded

    def _check_train_ramps(self, horizon: int) -> None:
        """`train_ramps="actual"` needs a learner of per-period units and at least one regressor that reads the base."""
        if self.train_ramps != "actual":
            return
        if unit_kind(self.learner) != PERIOD:
            raise ValueError(
                f"{self.name}: train_ramps='actual' replaces a training row's regressors period by period, which a pooled "
                "learner's stacked rows don't take in this step: use a per-period learner"
            )
        if not self._ramp_twins(horizon):
            raise ValueError(
                f"{self.name}: train_ramps='actual' replaces the learner's regressors that read the base "
                f"({self.base!r}, or lagged by hours or minutes), and none does: list the base or its hour lag as a predictor"
            )

    def _chained_kept(
        self, data: pd.DataFrame, lists: Dict[Tuple[int, int], List[str]]
    ) -> Optional[Dict[int, np.ndarray]]:
        """The rows the coverage of chained inputs counts (`BaseModel._check_chained`): those whose target date is native, per
        horizon of `lists`; the others drop from every fit whatever the upstream holds."""
        if self._check_target is None:
            return None
        return self._kept_rows(data, self._check_target, sorted({hz for _, hz in lists}))

    def _kept_rows(self, data: pd.DataFrame, target: str, horizons: Sequence[int]) -> Dict[int, np.ndarray]:
        """Horizon -> which rows of `data` (in its order) have a native target date at that horizon: with a date rule those
        dated from `native - h` on, with `"distinct"` by the frame's own native dates."""
        index = data.index
        wall = index.tz_localize(None) if index.tz is not None else index
        rows = np.asarray(wall.normalize().asi8 // pd.Timedelta(days=1).value, dtype=np.int64) + _EPOCH_ORDINAL
        if self.native != NATIVE_DISTINCT:
            first = datetime.date.fromisoformat(self.native).toordinal()
            return {hz: rows + hz >= first for hz in horizons}
        ordinals, flags = self._native_dates(data[target])
        out = {}
        for hz in horizons:
            at = np.searchsorted(ordinals, rows + hz)
            found = at < len(ordinals)
            out[hz] = (
                found
                & (ordinals[np.minimum(at, len(ordinals) - 1)] == rows + hz)
                & flags[np.minimum(at, len(ordinals) - 1)]
            )
        return out

    def _check_base_chained(
        self,
        data: pd.DataFrame,
        bases: Dict[Tuple[int, int], List[str]],
        names: List[str],
        information_set: Any,
        cut_rules: Any,
        availability: str,
        issued: Optional[Sequence[datetime.date]],
        weekdays: Optional[Sequence[int]],
    ) -> None:
        """A warning where a base name isn't read from another pipeline's stored forecasts; the late-upstream check of one that
        is (`_chained.check` without the coverage of training rows, which don't read the base), its record merged into the
        manifest's `chained_inputs` and its rows into the listing."""
        rules = information_set if information_set is not None else cut_rules
        unchained = [name for name in names if rules is None or rules.chained_of(name) is None]
        if unchained:
            what = (
                "can't be told to be a chained column without an information set"
                if rules is None
                else "is no chained column (a ForecastSource's, registered by information_set.with_source_rules(sources))"
            )
            warnings.warn(
                f"{self.name}: the base ({', '.join(unchained)}) {what}, so the forecast may not be built on out-of-sample "
                "forecasts of the hourly level: regressors built from the base may hold one thing on the training rows and "
                "another on the issue row. Chain the hourly model's stored forecasts in with a ForecastSource.",
                UserWarning,
                stacklevel=outside_stacklevel(),
            )
        if information_set is None:
            return
        days = None if issued is None else listed_days(issued, weekdays)
        found = _chained.check(self.name, data, bases, information_set, availability, days, None, self._freq)
        if found.record:
            self._chained_record = {**found.record, **(self._chained_record or {})}
        if found.searched:
            self._chained_searches = {**found.searched, **(self._chained_searches or {})}
        if found.listing:
            self._availability_listing = _without_repeats(self._availability_listing, found.listing)
            self._window_listings = {
                window: _without_repeats(listed, found.listing) for window, listed in self._window_listings.items()
            }

    def __repr__(self) -> str:
        return (
            f"ShapeModel(base={self.base!r}, learner={type(self.learner).__name__}({self.learner.name!r}), "
            f"native={self.native!r}, name={self.name!r})"
        )


__all__ = [
    "ShapeModel",
    "NATIVE_DISTINCT",
    "TRAIN_RAMPS",
    "actual_column",
    "hour_mean_column",
    "native_column",
    "hour_means",
    "distinct_dates",
]
