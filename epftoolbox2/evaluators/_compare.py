"""Put the forecasts of several models on one grid of forecast keys, and compare them on the keys they share.

The kernels in `stats.py` pair their inputs by position. Everything here exists so that what reaches them is aligned:
a comparison only ever sees the forecasts all its models hold (same key, finite prediction and actual), and the loss
of a day is the mean absolute error over the periods of that day that those forecasts cover.

Shared by the set-level evaluators and by the comparison methods of `EvaluationReport`, so that a column of `summary()`
and the matching table give the same number.

Exact clones, models with the same predictions on the keys compared, are one model to a test: an `AverageEnsemble` with `top=1`
is a clone of what it chose as a matter of course. In a Holm family the keys compared are each model's with the benchmark, so models
are one hypothesis when those slices are the same, and one that repeats the benchmark tests nothing (`pair_clone_groups`,
`adjust_family`). A confidence set or a ranking is on the keys of the whole set: it is made without the extra copies and gives each
twin the result of the one kept (`clone_groups`, `SetComparison.kept`, `.twin_of`). Nothing changes for a table without clones.

With several horizons pooled, one target day is forecast from several run dates (horizons 1 to 7 issued every day: neighbouring run
dates share six), so the losses by run date share their errors with their neighbours. The default tests and bootstraps are then made
twice, on the losses by run date and on the same errors grouped by target day (`TargetDays`), and the more cautious answer counts. A
slice of one horizon has one run date per target day: the two groupings are the same thing, and there is one test as ever.
"""

import functools
import math
import warnings
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import stats
from .base import FORECAST_KEYS

# Two models that disagree on the actual price of a forecast by more than this (relative) were not given the same task.
_ACTUAL_TOLERANCE = 1e-9
# How many sets of bootstrap indices stay in memory. One set is `reps x n` integers (11.7 MB at 4000 x 365).
_INDEX_SETS = 4
# A model confidence set takes this many distinct models: exact clones count once.
MIN_SET_MODELS = 3
# Periods of a whole local day; a day with any other number of shared periods is a partial one.
_WHOLE_DAY_PERIODS = (23, 24, 25, 92, 96, 100)
# Below this many days nothing here gives a verdict, whatever its p-value: the normal approximation of the DM test
# rejects a true null 9 % of the time at 30 days, 21 % at 7 and 35 % at 3.
MIN_VERDICT_DAYS = 30
# Block length of the bootstraps of daily losses: a week of a run of every day.
DEFAULT_BLOCK = 7
# Test lengths behind the messages of the comparison tables, in calendar days from the first issue day to the last: below the
# first a comparison says very little, and below the second it lacks a whole year of seasons. A run issued on Fridays alone has
# 104 days of forecasts over two years, so its length is that span, while its `n_days` (the observations, which the verdict,
# the HAC lag and the intervals read) stays 104.
SHORT_TEST_DAYS = 182
FULL_TEST_DAYS = 365


class ModelFrames(dict):
    """`{model: frame}` of one group, as the report hands it to `Evaluator.compute_group`.

    A plain dict to whoever reads it. It remembers which grouping it was cut by and the frequency of each model's results
    (`freqs`, `{model: "1h" | "15min" | "1D"}`, empty when not known), and builds the loss panel at most once, however many
    evaluators of the group ask for it.
    """

    def __init__(
        self,
        frames: Mapping[str, pd.DataFrame],
        group_keys: Sequence[str] = (),
        freqs: Optional[Mapping[str, str]] = None,
    ):
        super().__init__(frames)
        self.group_keys = tuple(group_keys)
        self.freqs: Dict[str, str] = dict(freqs or {})
        self._panel: Optional["LossPanel"] = None

    @property
    def panel(self) -> "LossPanel":
        if self._panel is None:
            self._panel = LossPanel(self)
        return self._panel


def panel_of(model_dfs: Mapping[str, pd.DataFrame]) -> "LossPanel":
    return model_dfs.panel if isinstance(model_dfs, ModelFrames) else LossPanel(model_dfs)


def is_per_hour(model_dfs: Mapping[str, pd.DataFrame]) -> bool:
    """Whether this group is one period of the day: its comparisons are a heatmap, never a verdict."""
    return "hour" in getattr(model_dfs, "group_keys", ())


def is_grouped(model_dfs: Mapping[str, pd.DataFrame]) -> bool:
    """Whether this is one group of a breakdown, which is short by nature, rather than the whole test."""
    return bool(getattr(model_dfs, "group_keys", ()))


class LossPanel:
    """The absolute errors of every model on one grid of forecast keys.

    `errors[i, j]` is |prediction - actual| of model j on key i, NaN when the model has no forecast there or its
    prediction or actual is not finite, and `predictions[i, j]` its prediction there. Keys are sorted by (run_date,
    target_date, horizon, hour), so days are in calendar order and every sum is the same however the records were written.

    Raises ValueError when a frame lacks a key column, has a missing key, or holds a key twice (that forecast would count
    twice). A frame without rows is a model without forecasts.

    `whole_day_periods` are the numbers of periods a whole day may have; a day of any other number of shared periods is
    counted as partial. A panel of daily aggregates has one period a day, so it passes `(1,)`.
    """

    def __init__(self, model_dfs: Mapping[str, pd.DataFrame], whole_day_periods: Sequence[int] = _WHOLE_DAY_PERIODS):
        self.models: List[str] = list(model_dfs)
        self.whole_day_periods = tuple(whole_day_periods)
        self._column = {name: j for j, name in enumerate(self.models)}
        frames = {name: df for name, df in model_dfs.items() if len(df)}
        for name, df in frames.items():
            missing = [k for k in FORECAST_KEYS if k not in df.columns]
            if missing:
                raise ValueError(
                    f"Comparing models needs the forecast keys {list(FORECAST_KEYS)}, but the frame of {name!r} lacks "
                    f"{missing}. Result records need run_date, target_date, hour and horizon."
                )

        if not frames:
            self.errors = np.empty((0, len(self.models)))
            self.predictions = np.empty((0, len(self.models)))
            self.hour = self.horizon = self._day = self._run_of_day = self._run_days = np.empty(0, dtype=np.int64)
            self._target_of_day = np.empty(0, dtype=np.int64)
            return

        coded, radix = [], []
        for column in ("run_date", "target_date", "horizon", "hour"):
            values = np.concatenate([df[column].to_numpy() for df in frames.values()])
            codes, uniques = pd.factorize(values, sort=True)
            if (codes < 0).any():
                raise ValueError(f"Comparing models: a frame has rows with a missing forecast key ({column}).")
            coded.append(codes.astype(np.int64))
            radix.append(uniques)
        sizes = [len(u) for u in radix]
        if math.prod(sizes) >= 2**63:
            raise ValueError(f"Comparing models: too many distinct forecast keys ({sizes}).")
        codes = coded[0]
        for part, size in zip(coded[1:], sizes[1:]):
            codes = codes * size + part
        keys, position = np.unique(codes, return_inverse=True)
        position = position.ravel()

        self.errors = np.full((len(keys), len(self.models)), np.nan)
        self.predictions = np.full((len(keys), len(self.models)), np.nan)
        reference = np.full(len(keys), np.nan)
        disagreeing = np.zeros(len(keys), dtype=bool)
        start = 0
        for name, df in frames.items():
            rows = position[start : start + len(df)]
            start += len(df)
            if np.bincount(rows, minlength=len(keys)).max() > 1:
                raise ValueError(
                    f"Comparing models needs each forecast key {list(FORECAST_KEYS)} once per model, but {name!r} has "
                    "duplicated keys (that forecast would count twice)."
                )
            prediction = np.asarray(df["prediction"], dtype=float)
            actual = np.asarray(df["actual"], dtype=float)
            finite = np.isfinite(prediction) & np.isfinite(actual)
            self.errors[rows[finite], self._column[name]] = np.abs(prediction[finite] - actual[finite])
            self.predictions[rows[finite], self._column[name]] = prediction[finite]

            seen = reference[rows[finite]]
            disagreeing[rows[finite]] |= np.abs(seen - actual[finite]) > _ACTUAL_TOLERANCE * np.maximum(
                1.0, np.abs(actual[finite])
            )
            reference[rows[finite]] = np.where(np.isnan(seen), actual[finite], seen)
        if disagreeing.any():
            warnings.warn(
                f"{int(disagreeing.sum())} forecasts have different actual prices across the models "
                f"({', '.join(frames)}): these models were not scored against the same data, so comparing them is "
                "not meaningful.",
                stacklevel=2,
            )

        run_code, target_code, horizon_code, hour_code = _digits(keys, sizes)
        # Each run date as a count of days, for the calendar span of a comparison.
        self._run_days = np.asarray(pd.to_datetime(radix[0]).values.astype("datetime64[D]"), dtype=np.int64)
        self.horizon = np.asarray(radix[2], dtype=np.int64)[horizon_code]
        self.hour = np.asarray(radix[3], dtype=np.int64)[hour_code]
        # A day of a model's forecasts is (run_date, horizon); codes in calendar order, then by horizon.
        day_key = run_code * sizes[2] + horizon_code
        day_keys, first, self._day = np.unique(day_key, return_index=True, return_inverse=True)
        self._day = self._day.ravel()
        self._run_of_day = day_keys // sizes[2]
        self._target_of_day = np.asarray(target_code, dtype=np.int64)[first]  # in calendar order, as the run dates

    def __contains__(self, model: str) -> bool:
        return model in self._column

    def column(self, model: str) -> int:
        return self._column[model]

    @property
    def horizons(self) -> List[int]:
        return [int(h) for h in np.unique(self.horizon)]

    def rows(self, horizon: Optional[int] = None) -> np.ndarray:
        """Positions of the keys of one horizon, or of all of them."""
        if horizon is None:
            return np.arange(len(self.horizon))
        return np.flatnonzero(self.horizon == horizon)

    def common(self, rows: np.ndarray, models: Iterable[str]) -> np.ndarray:
        """The positions in `rows` where every one of `models` has a finite forecast."""
        columns = [self._column[m] for m in models]
        return rows[~np.isnan(self.errors[np.ix_(rows, columns)]).any(axis=1)]

    def clone_groups(self, rows: np.ndarray, models: Sequence[str]) -> List[List[str]]:
        """The groups of `models`, in their order, with exactly the same forecasts on the keys `rows`: the same keys held and
        the same prediction on each, bit for bit. A model with no forecast there is nobody's clone."""
        groups: Dict[bytes, List[str]] = {}
        for model in models:
            held = self.predictions[rows, self._column[model]]
            if not np.isnan(held).all():
                groups.setdefault((held + 0.0).tobytes(), []).append(model)  # + 0.0: -0.0 is the same prediction as 0.0
        return [group for group in groups.values() if len(group) > 1]

    def pair_clone_groups(self, rows: np.ndarray, models: Sequence[str], benchmark: str) -> List[List[str]]:
        """The groups of `models` that are one test against `benchmark` on the keys of `rows`: each model's slice, the keys it
        shares with the benchmark and its predictions there, is the same, bit for bit. A model whose slice repeats the benchmark
        tests nothing, and is grouped with it, first. A model sharing no key with the benchmark is nobody's clone."""
        column = self._column[benchmark]
        repeats: List[str] = []
        groups: Dict[Tuple[bytes, bytes], List[str]] = {}
        for model in models:
            shared = self.common(rows, (model, benchmark))
            if not len(shared):
                continue
            held = self.predictions[shared, self._column[model]] + 0.0  # -0.0 is the same prediction as 0.0
            if held.tobytes() == (self.predictions[shared, column] + 0.0).tobytes():
                repeats.append(model)
            else:
                groups.setdefault((shared.tobytes(), held.tobytes()), []).append(model)
        tested = [group for group in groups.values() if len(group) > 1]
        return [[benchmark, *repeats], *tested] if repeats else tested

    def day_ids(self, rows: np.ndarray) -> np.ndarray:
        """The day of each key in `rows`: an integer per (run_date, horizon), the delivered curve of one target day, in calendar
        order (a later run date or horizon has a larger id). What `daily` groups by."""
        return self._day[rows]

    def run_days(self, rows: np.ndarray) -> np.ndarray:
        """The run date of each key in `rows`, as a count of days since 1970-01-01."""
        return self._run_days[self._run_of_day[self._day[rows]]]

    def daily(self, rows: np.ndarray, models: Sequence[str]) -> "DailyLosses":
        """Daily losses of `models` on exactly the keys in `rows`, which all of them must hold.

        The loss of (run_date, horizon) is the mean absolute error over its periods, whatever their number (23, 24, 25,
        92, 96, 100, or fewer when forecasts are missing). When `rows` span several horizons a run_date's loss is the mean
        of its horizons' losses. `sums` holds the error sums behind them, one row per run_date: their ratio is the ratio
        of forecast-weighted MAEs.
        """
        day = self._day[rows]
        count = np.bincount(day, minlength=len(self._run_of_day))
        present = np.flatnonzero(count)
        run_ids, run_position = np.unique(self._run_of_day[present], return_inverse=True)
        horizons_per_run = np.bincount(run_position)
        losses = np.empty((len(run_ids), len(models)))
        sums = np.empty((len(run_ids), len(models)))
        for i, model in enumerate(models):
            day_sum = np.bincount(day, weights=self.errors[rows, self._column[model]], minlength=len(count))[present]
            losses[:, i] = np.bincount(run_position, weights=day_sum / count[present]) / horizons_per_run
            sums[:, i] = np.bincount(run_position, weights=day_sum)
        partial = int(np.isin(count[present], self.whole_day_periods, invert=True).sum())
        span = int(self._run_days[run_ids[-1]] - self._run_days[run_ids[0]] + 1) if len(run_ids) else 0
        return DailyLosses(losses=losses, sums=sums, n_forecasts=len(rows), partial_days=partial, span_days=span)

    def target_days(self, rows: np.ndarray, models: Sequence[str]) -> Optional["TargetDays"]:
        """The errors behind `daily(rows, models)` grouped by target day, or None when no target day of `rows` is forecast from
        two run dates: one horizon, or issues further apart than the horizons reach (Fridays at horizons 3 to 9)."""
        day = self._day[rows]
        count = np.bincount(day, minlength=len(self._run_of_day))
        present = np.flatnonzero(count)
        targets, target = np.unique(self._target_of_day[present], return_inverse=True)
        if len(targets) == len(present):
            return None
        target = target.ravel()
        runs, run = np.unique(self._run_of_day[present], return_inverse=True)
        run = run.ravel()
        # The weight of a (run date, horizon) in the mean of `daily().losses`.
        weight = 1 / (len(runs) * np.bincount(run)[run])
        losses = np.empty((len(targets), len(models)))
        sums = np.empty((len(targets), len(models)))
        for i, model in enumerate(models):
            day_sum = np.bincount(day, weights=self.errors[rows, self._column[model]], minlength=len(count))[present]
            loss = day_sum / count[present]
            mean = float(weight @ loss)
            losses[:, i] = mean + len(targets) * np.bincount(target, weights=weight * (loss - mean))
            sums[:, i] = np.bincount(target, weights=day_sum)
        return TargetDays(losses=losses, sums=sums)


@dataclass(frozen=True)
class DailyLosses:
    """`losses` and `sums` are days x models. `n_forecasts` is the number of keys behind them, for each model, and
    `partial_days` how many (run_date, horizon) among them hold only part of a day. `span_days` is the calendar span of their
    run dates, first to last, both counted: `n_days` with a forecast on every day, more with holes or weekly issues."""

    losses: np.ndarray
    sums: np.ndarray
    n_forecasts: int
    partial_days: int = 0
    span_days: int = 0

    @property
    def n_days(self) -> int:
        return self.losses.shape[0]

    def mae(self) -> np.ndarray:
        """Forecast-weighted MAE of every model, NaN without forecasts."""
        if self.n_forecasts == 0:
            return np.full(self.losses.shape[1], np.nan)
        return self.sums.sum(axis=0) / self.n_forecasts


@dataclass(frozen=True)
class TargetDays:
    """The daily losses of a slice that pools horizons, one row per target day in calendar order.

    Issued every day at horizons 1 to 7, two neighbouring run dates forecast six target days in common. An error is mostly
    that of its target day (the price nobody foresaw), so the losses by run date are a moving average of the target days' and
    strongly autocorrelated, 0.8 at lag 1, which neither the Newey-West lag nor blocks of a week allow for: a true null was
    rejected 13 % of the time at 5 % over 365 run dates and 16 % over 182. Grouped by target day, the same errors depend on each other no more than those of
    one horizon do. An error of the issue (a model that got that day's inputs wrong at every horizon) is the other way round:
    independent by run date, a moving average by target day. Each grouping sees all of one kind and part of the other, and
    either one alone understates the variance in the other's case, so the default tests take both and keep the larger variance,
    the wider interval, the larger set. With a good part of both kinds in one series the larger variance is still a little small
    (7 % over 365 run dates, 8 % over 182, as before). The lag and the block stay those of one horizon: longer ones at the run dates neither
    reach the size (longer blocks made the confidence set worse) nor help weekly issues.

    `losses[t]` is `m + T * sum(w * (l - m))` over the (run date, horizon) pairs with target day t: `l` a pair's daily loss, `w`
    its weight in the mean `m` of `DailyLosses.losses`, T the number of target days. So its mean is that same `m`, whatever
    forecasts are missing, and only the variance of a test reads the grouping. `sums` are the error sums per target day.
    """

    losses: np.ndarray
    sums: np.ndarray

    @property
    def n_days(self) -> int:
        return self.losses.shape[0]


def _digits(codes: np.ndarray, sizes: Sequence[int]) -> Tuple[np.ndarray, ...]:
    """Undo the mixed-radix coding of `codes`, most significant digit first."""
    digits = []
    for size in reversed(sizes):
        digits.append(codes % size)
        codes = codes // size
    return tuple(reversed(digits))


@functools.lru_cache(maxsize=_INDEX_SETS)
def _shared_indices(n: int, block: float, reps: int, seed: int, kind: str) -> np.ndarray:
    indices = stats.block_bootstrap_indices(n, block, reps, seed, kind=kind)
    indices.setflags(write=False)
    return indices


def bootstrap_indices(n: int, block: float, reps: int, seed: int, kind: str = "circular") -> np.ndarray:
    """Bootstrap indices that depend only on these arguments, so a pair's interval does not depend on the other models
    of the table, and all pairs with the same number of days share one draw (drawing is most of the cost of a group)."""
    return _shared_indices(int(n), block, int(reps), int(seed), kind)


@dataclass(frozen=True)
class PairComparison:
    """A model against a benchmark on the keys they share. NaN where the sample is too small to tell."""

    n_days: int
    n_forecasts: int
    mae: float
    mae_benchmark: float
    ratio: float
    ci_low: float
    ci_high: float
    statistic: float
    p_value: float
    mde: float
    partial_days: int = 0
    span_days: int = 0  # calendar days from the first run date to the last: what the test-length messages read
    target_days: int = 0  # rows of the `TargetDays` a default setting also read; 0 when all ran on the run dates alone
    tested_days: int = 0  # observations behind `p_value`: `n_days`, or the target days if fewer: what `verdict` reads


def compare_pair(
    panel: LossPanel,
    model: str,
    benchmark: str,
    rows: np.ndarray,
    variance: str = "hac",
    lag: Optional[int] = None,
    interval: Optional[float] = 0.95,
    block: Optional[float] = None,
    reps: int = 4000,
    seed: int = 0,
) -> PairComparison:
    """Compare `model` with `benchmark` on the keys of `rows` that both hold, and on nothing else.

    `mae` and `mae_benchmark` are forecast-weighted and `ratio = mae / mae_benchmark`. The interval resamples daily error
    sums, so it agrees with that ratio on 23 and 25-hour days. The DM test takes daily mean losses. With 24 periods on
    every day the two are the same thing up to a factor. With days of very different lengths they can disagree: see
    `verdict`. There is no interval when the days fit in one block: every resample would hold all of them.

    `lag=None` and `block=None` are the defaults: `stats.default_lag` and `DEFAULT_BLOCK`, on the losses by run date and, where
    `rows` forecast a target day from several run dates (pooled horizons), on those by target day too (`TargetDays`). Of the
    two, the test is the one with the smaller statistic, `mde` the larger one, and the interval covers both. A `lag` or a `block`
    given is used as it is, on the losses by run date alone. The plain variance knows no dependence and stays there too
    (epftoolbox's test); `mde` is always the HAC one.
    """
    shared = panel.common(rows, (model, benchmark))
    nan = float("nan")
    if len(shared) == 0:
        return PairComparison(0, 0, nan, nan, nan, nan, nan, nan, nan, nan)

    daily = panel.daily(shared, (model, benchmark))
    mae, mae_benchmark = (float(v) for v in daily.mae())
    if mae_benchmark > 0:
        ratio = mae / mae_benchmark
    else:
        ratio = math.inf if mae > 0 else nan
    n_days = daily.n_days
    statistic = p_value = ci_low = ci_high = mde = nan
    pooled = panel.target_days(shared, (model, benchmark)) if lag is None or block is None else None

    hac = [daily] if pooled is None or lag is not None else [daily, pooled]
    tested = [daily] if variance == "plain" else hac
    if lag is None or lag < n_days:
        if min(days.n_days for days in tested) >= 2:
            results = [stats.dm_test(d.losses[:, 0], d.losses[:, 1], variance=variance, lag=lag) for d in tested]
            result = min(results, key=lambda r: abs(r.statistic))
            statistic, p_value = result.statistic, result.p_value
        if min(days.n_days for days in hac) >= 2 and mae_benchmark > 0:
            mde = max(stats.minimum_detectable_effect(d.losses[:, 0], d.losses[:, 1], lag=lag) for d in hac)

    resampled = [daily] if pooled is None or block is not None else [daily, pooled]
    length = DEFAULT_BLOCK if block is None else block
    if min(days.n_days for days in resampled) > length and interval is not None and mae_benchmark > 0:
        with np.errstate(divide="ignore", invalid="ignore"):  # a sample of days on which the benchmark is exact
            found = [
                stats.ratio_interval(
                    days.sums[:, 0],
                    days.sums[:, 1],
                    level=interval,
                    indices=bootstrap_indices(days.n_days, length, reps, seed),
                )
                for days in resampled
            ]
        ci_low, ci_high = float(np.min([f.low for f in found])), float(np.max([f.high for f in found]))
    return PairComparison(
        n_days=n_days,
        n_forecasts=daily.n_forecasts,
        mae=mae,
        mae_benchmark=mae_benchmark,
        ratio=ratio,
        ci_low=ci_low,
        ci_high=ci_high,
        statistic=statistic,
        p_value=p_value,
        mde=mde,
        partial_days=daily.partial_days,
        span_days=daily.span_days,
        target_days=0 if pooled is None or (lag is not None and interval is None) else pooled.n_days,
        tested_days=min(days.n_days for days in tested),
    )


def adjust(p_values: Sequence[float], correction: Optional[str]) -> np.ndarray:
    """Holm-adjusted p-values (NaN entries were not tested and do not count), or all NaN without a correction."""
    p = np.asarray(p_values, dtype=float)
    return stats.holm(p) if correction == "holm" else np.full(p.shape, np.nan)


def adjust_family(
    panel: LossPanel,
    rows: np.ndarray,
    models: Sequence[str],
    benchmark: str,
    p_values: Sequence[float],
    correction: Optional[str],
) -> Tuple[np.ndarray, int, List[List[str]]]:
    """`(adjusted p-values, m, clones)` of `models` against `benchmark`, each tested on the keys of `rows` it shares with it.

    A family holds distinct tests. A clone repeats its twin's test and shares its adjusted p-value, and a clone of the benchmark
    tests nothing, so neither counts in `m`: an ensemble with `top=1` in the table must not change a verdict about another model.
    Without clones this is `adjust` and the number of finite p-values. Clones are `LossPanel.pair_clone_groups`.
    """
    p = np.asarray(p_values, dtype=float)
    clones = panel.pair_clone_groups(rows, models, benchmark)
    if not clones:
        return adjust(p, correction), int(np.isfinite(p).sum()), []
    kept = {name: name for name in models}
    kept.update({name: group[0] for group in clones for name in group})
    family = [i for i, name in enumerate(models) if kept[name] == name]
    adjusted = np.full(p.shape, np.nan)
    adjusted[family] = adjust(p[family], correction)
    position = {name: i for i, name in enumerate(models)}
    for i, name in enumerate(models):
        if kept[name] == benchmark:
            adjusted[i] = 1.0 if correction == "holm" else np.nan
        else:
            adjusted[i] = adjusted[position[kept[name]]]
    return adjusted, int(np.isfinite(p[family]).sum()), clones


def verdict(pair: PairComparison, p_value: float, alpha: float) -> Optional[str]:
    """`better`, `worse` or `no difference` for a model against its benchmark, `p_value` being the one to read at `alpha`.

    None when nothing was tested, on fewer than `MIN_VERDICT_DAYS` days (run dates, or target days where the test also ran on
    those and they are fewer), and when the test and the ratio point in opposite directions. The test weighs every day the same
    and the ratio every forecast, so that takes days of very different lengths, and a row must not say `better` next to an
    interval above 1.
    """
    if math.isnan(p_value) or pair.tested_days < MIN_VERDICT_DAYS:
        return None
    if p_value >= alpha:
        return "no difference"
    better = pair.statistic > 0
    if better != (pair.ratio < 1):
        return None
    return "better" if better else "worse"


def short_test_message(n_days: int, span_days: Optional[int] = None) -> Optional[str]:
    """What to say about a comparison of `n_days` days of forecasts over `span_days` calendar days (`n_days` if not given);
    None for a span of at least a year. The span is what says whether every season is in: 104 Fridays are two years."""
    span = n_days if span_days is None else span_days
    if span >= FULL_TEST_DAYS:
        return None
    over = "" if span == n_days else f" of forecasts over {span} calendar days"
    return (
        f"The comparison rests on {n_days} days{over}, less than a year: it does not see every season, and even one test "
        "year only resolves differences of about 5 % of the MAE."
    )


def too_few_distinct_models(compared: "SetComparison") -> Optional[str]:
    """What to say when collapsing exact clones leaves fewer distinct models than a confidence set takes, or None."""
    distinct = len(compared.kept)
    if distinct >= MIN_SET_MODELS or len(compared.models) < MIN_SET_MODELS:
        return None
    return (
        f"The model confidence set needs at least {MIN_SET_MODELS} models, and these are {distinct} once exact clones count once "
        f"(clones: {[list(group) for group in compared.clones]}): its columns are NaN."
    )


def warn_if_short(n_days: int, stacklevel: int = 2, span_days: Optional[int] = None) -> None:
    """Warn on a comparison spanning very few calendar days (`span_days`, `n_days` if not given), for a table that has no
    `attrs` to leave a note in."""
    if (n_days if span_days is None else span_days) < SHORT_TEST_DAYS:
        warnings.warn(
            f"{short_test_message(n_days, span_days)} Below {SHORT_TEST_DAYS} days read it as indicative only.",
            stacklevel=stacklevel + 1,
        )


@dataclass(frozen=True)
class SetComparison:
    """Models on the keys all of them hold. `limited_by`: how many forecasts each model lacks against the others. `clones`:
    the groups of models with the same predictions on those keys. A kernel takes the columns `kept`, the first of each group and
    every other model, and `twin_of` gives each model's place among them. `pooled`: the same losses by target day, where the keys
    forecast one from several run dates."""

    models: List[str]
    daily: DailyLosses
    limited_by: Dict[str, int]
    clones: Tuple[Tuple[str, ...], ...] = ()
    pooled: Optional[TargetDays] = None

    def resampled(self, block: Optional[float]) -> Tuple[List[np.ndarray], float]:
        """`(losses of each bootstrap, block)`: by run date, and by default (`block` None: `DEFAULT_BLOCK`) by target day too where
        `pooled` has them. A `block` given resamples the run dates alone."""
        if block is not None:
            return [self.daily.losses], block
        return [self.daily.losses] + ([] if self.pooled is None else [self.pooled.losses]), DEFAULT_BLOCK

    def days(self, block: Optional[float]) -> int:
        """How many days those bootstraps rest on: the run dates, or the target days if they are fewer."""
        return min(len(losses) for losses in self.resampled(block)[0])

    def day_kind(self, block: Optional[float]) -> str:
        """What `days` counts, for a message: "day", or "target day" where those are fewer than the run dates of `n_days`."""
        return "day" if self.days(block) == self.daily.n_days else "target day"

    @property
    def kept(self) -> List[int]:
        extra = {name for group in self.clones for name in group[1:]}
        return [j for j, name in enumerate(self.models) if name not in extra]

    @property
    def twin_of(self) -> np.ndarray:
        first = {name: group[0] for group in self.clones for name in group}
        place = {self.models[j]: i for i, j in enumerate(self.kept)}
        return np.array([place[first.get(name, name)] for name in self.models], dtype=int)


def compare_set(panel: LossPanel, models: Sequence[str], rows: np.ndarray) -> SetComparison:
    """The daily losses of `models` on the keys of `rows` that all of them hold (the model set's common keys)."""
    columns = [panel.column(m) for m in models]
    held = ~np.isnan(panel.errors[np.ix_(rows, columns)])
    union = held.any(axis=1).sum()
    short = {m: int(union - held[:, j].sum()) for j, m in enumerate(models)}
    limited_by = dict(sorted(((m, k) for m, k in short.items() if k > 0), key=lambda item: (-item[1], item[0])))
    common = rows[held.all(axis=1)]
    clones = tuple(tuple(group) for group in panel.clone_groups(common, models))
    return SetComparison(
        list(models), panel.daily(common, models), limited_by, clones, panel.target_days(common, models)
    )


def confidence_set(
    compared: SetComparison, alpha: float, statistic: str, block: Optional[float], reps: int, seed: int
) -> stats.MCSResult:
    """The model confidence set of `compared`, in which twins have one result: the set is made without the extra copies, whose
    difference has no variance, and twins fall together. Raises ValueError on a degenerate set, naming the models. It takes two
    distinct models at least, and its callers ask for `MIN_SET_MODELS`. With two bootstraps (`compared.resampled`) a model is in the
    set if it is in either: its p-value is the larger one."""
    resampled, length = compared.resampled(block)
    kept = compared.kept
    names = [compared.models[j] for j in kept]
    try:
        results = [
            stats.model_confidence_set(
                losses[:, kept],
                alpha=alpha,
                statistic=statistic,
                indices=bootstrap_indices(len(losses), length, reps, seed, kind="stationary"),
            )
            for losses in resampled
        ]
    except ValueError as exc:
        raise ValueError(f"{exc} (models by column: {', '.join(names)})") from exc
    result = results[0]
    if len(results) > 1:
        p_values = np.maximum.reduce([found.p_values for found in results])
        order = tuple(sorted(result.elimination_order, key=lambda j: p_values[j]))
        result = replace(result, p_values=p_values, elimination_order=order)
    if len(kept) == len(compared.models):
        return result
    twin_of = compared.twin_of
    order = tuple(j for place in result.elimination_order for j in np.flatnonzero(twin_of == place).tolist())
    return replace(result, p_values=result.p_values[twin_of], elimination_order=order)
