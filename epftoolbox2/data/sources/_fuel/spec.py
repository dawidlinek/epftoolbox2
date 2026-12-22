"""The pieces every FuelSource provider shares: when an observation becomes known (`Release`), what a series is
(`FuelSeries`), the provider interface (`Provider`), and the point-in-time step (`as_known`).

An observation is one value for one period of a series: a day (a gas day, a trading day, an auction day, the
price date of a weekly bulletin) or a calendar month. Its period is the date it is labelled with in the
provider's own calendar, as a naive `pd.Timestamp` at midnight (the first day of the month for a monthly series).
`Release.instants` maps each period to the UTC instant from which the value counts as known. `as_known` then gives,
for each local day D of the market, the newest observation whose release instant is at or before the issue time on D.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...._date_utils import epoch_ns

PERIODS = ("day", "month")
RELEASE_KINDS = ("after_day", "monthly")
VINTAGES = ("snapshot", "row_stamp", "last_write_stamp", "latest_revision")


def parse_time(value: str) -> Tuple[int, int]:
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", str(value))
    if not match or int(match[1]) > 23 or int(match[2]) > 59:
        raise ValueError(f"Expected a time 'HH:MM' between 00:00 and 23:59, got {value!r}")
    return int(match[1]), int(match[2])


def check_zone(zone: str) -> None:
    try:
        pd.Timestamp("2000-01-01", tz=zone)
    except Exception as exc:
        raise ValueError(f"Unknown time zone {zone!r}") from exc


def localize(wall: pd.DatetimeIndex, zone: str, later: bool) -> pd.DatetimeIndex:
    """Wall-clock times in `zone` as UTC instants. A time that occurs twice (autumn switch) or not at all (spring
    switch) is resolved to the later possible instant when `later`, else to the earlier one, so the caller can
    always take the conservative side: a release as late as possible, an issue as early as possible."""
    if len(wall) == 0:
        return pd.DatetimeIndex([], tz="UTC")
    ambiguous = np.full(len(wall), not later)  # True = the DST (first, earlier) occurrence
    nonexistent = "shift_forward" if later else "shift_backward"
    return wall.tz_localize(zone, ambiguous=ambiguous, nonexistent=nonexistent).tz_convert("UTC")


@dataclass(frozen=True)
class Release:
    """When the observation of a period becomes known.

    Kinds:
        after_day: known at `time` (wall clock in `zone`) on the period's date + `days_after` days. A gas day X
            known from 00:00 Berlin on X+2 is `Release("after_day", days_after=2, zone="Europe/Berlin")`.
        monthly:   known at `time` in `zone` on day `day_of_month` of the month `months_after` months after the
            period's month. Month M known from the 10th of M+1 is `Release("monthly", months_after=1,
            day_of_month=10)`.

    Defaults in the catalogue are conservative: the latest plausible release, not the typical one. `note` cites
    the evidence (what was measured, when).
    """

    kind: str = "after_day"
    days_after: int = 1
    time: str = "00:00"
    zone: str = "Europe/Brussels"
    months_after: int = 1
    day_of_month: int = 1
    note: str = ""

    def __post_init__(self):
        if self.kind not in RELEASE_KINDS:
            raise ValueError(f"Unknown release kind {self.kind!r}. Kinds: {list(RELEASE_KINDS)}")
        parse_time(self.time)
        check_zone(self.zone)
        for name in ("days_after", "months_after", "day_of_month"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"Release.{name} must be an integer, got {value!r}")
        if self.kind == "after_day" and self.days_after < 0:
            raise ValueError(
                f"Release.days_after must be >= 0 (a value is not known before its day), got {self.days_after}"
            )
        if self.kind == "monthly":
            if self.months_after < 1:
                raise ValueError(
                    f"Release.months_after must be >= 1 (a month is not known before it ends), got {self.months_after}"
                )
            if not 1 <= self.day_of_month <= 28:
                raise ValueError(f"Release.day_of_month must be between 1 and 28, got {self.day_of_month}")

    def instants(self, periods: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """The UTC instant from which each period's observation is known. `periods` are naive dates."""
        periods = pd.DatetimeIndex(periods).normalize()
        hours, minutes = parse_time(self.time)
        clock = pd.Timedelta(hours=hours, minutes=minutes)
        if self.kind == "after_day":
            days = periods + pd.Timedelta(days=int(self.days_after))
        else:
            first = periods.to_period("M").to_timestamp()
            days = (first + pd.DateOffset(months=int(self.months_after))) + pd.Timedelta(
                days=int(self.day_of_month) - 1
            )
            days = pd.DatetimeIndex(days)
        return localize(pd.DatetimeIndex(days) + clock, self.zone, later=True)

    def with_overrides(self, overrides: Optional[Dict[str, Any]]) -> "Release":
        if not overrides:
            return self
        unknown = sorted(set(overrides) - set(asdict(self)))
        if unknown:
            raise ValueError(f"Unknown Release field(s) {unknown}. Fields: {sorted(asdict(self))}")
        note = overrides.get("note") or f"user override of the default ({self.describe()})"
        return replace(self, **{**overrides, "note": note})

    def describe(self) -> str:
        if self.kind == "after_day":
            return f"day X known {self.time} {self.zone} on X+{self.days_after}"
        return f"month M known {self.time} {self.zone} on day {self.day_of_month} of M+{self.months_after}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FuelSeries:
    """One series a FuelSource can emit.

    Attributes:
        id: the series name, also the column name after the prefix (`fuel_<id>`).
        provider: the name of the `Provider` that downloads it.
        key: what the provider needs to find the series (a ticker, an indicator code, a column name).
        unit: native unit, e.g. "EUR/MWh"; the source never converts.
        period: "day" or "month".
        release: the default `Release`.
        max_age: days after the last day of its period after which a value counts as stale: the column is NaN
            from then on until a newer value is known (with a warning).
        vintage: what the provider's archive holds (`information_set.VINTAGES`): "snapshot" for values never
            revised, "latest_revision" when the provider may restate history.
        description: one line for the docs and the rule's note.
        history: the first period the provider has, as "YYYY-MM-DD" (documentation only).
        revision_days: how far back a provider may still revise (days); rows of D whose newest usable period is
            that recent are refetched instead of being served from the cache. 0 for a snapshot.
    """

    id: str
    provider: str
    key: str
    unit: str
    period: str
    release: Release
    max_age: int
    vintage: str
    description: str
    history: str = ""
    revision_days: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.id) or re.search(r"_(d|h|min|s)\d*$", self.id):
            raise ValueError(f"Series id {self.id!r} must be snake_case and must not end like a shift suffix")
        if self.period not in PERIODS:
            raise ValueError(f"FuelSeries.period must be one of {PERIODS}, got {self.period!r}")
        if self.vintage not in VINTAGES:
            raise ValueError(f"FuelSeries.vintage must be one of {VINTAGES}, got {self.vintage!r}")
        if self.max_age < 1:
            raise ValueError(f"FuelSeries.max_age must be >= 1 day, got {self.max_age}")

    def last_days(self, periods: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """The last calendar day each period covers: the date itself for a day, the month's last day for a month."""
        periods = pd.DatetimeIndex(periods).normalize()
        if self.period == "day":
            return periods
        return periods + pd.offsets.MonthEnd(0)


class Provider:
    """Downloads observations for one or more series of one provider.

    Subclasses set `name` and `attribution`, and implement `fetch`. They get an `Http` helper with retries and a
    logger; they never cache to disk themselves (the DataPipeline cache keeps the source's output).
    """

    name: str = ""
    attribution: str = ""

    def fetch(
        self, http: Any, series: Sequence[FuelSeries], since: pd.Timestamp, until: pd.Timestamp
    ) -> Dict[str, pd.Series]:
        """Observations for each series id in `series`, covering at least the periods from `since` to `until`
        (naive dates, both included; returning more is fine).

        Each value is a float `pd.Series` indexed by the period (naive midnight `pd.Timestamp`, the first day of
        the month for a monthly series), sorted, without duplicate periods. A period the provider lists without a
        value may be left out or be NaN. A period whose value is not final yet (today's live bar) may be present:
        `as_known` only uses it once its release instant has passed at the issue time.
        """
        raise NotImplementedError


def clean_observations(observations: pd.Series, series_id: str) -> pd.Series:
    """Validate and normalise a provider's output: float values on naive, normalised, unique, sorted periods."""
    if not isinstance(observations, pd.Series):
        raise TypeError(f"{series_id}: a provider must return a pd.Series, got {type(observations).__name__}")
    index = pd.DatetimeIndex(observations.index)
    if index.tz is not None:
        raise ValueError(f"{series_id}: observation periods must be naive dates in the provider's calendar")
    out = pd.Series(pd.to_numeric(observations.to_numpy(), errors="coerce"), index=index.normalize(), dtype=float)
    if out.index.has_duplicates:
        duplicated = out.index[out.index.duplicated()].unique()[:5]
        raise ValueError(f"{series_id}: duplicate observation periods {list(duplicated.strftime('%Y-%m-%d'))}")
    return out.dropna().sort_index()


def issue_instants(days: pd.DatetimeIndex, issue_time: str, zone: str) -> pd.DatetimeIndex:
    """The UTC instant of `issue_time` (wall clock in `zone`) on each local date in `days`; a wall-clock time that
    falls in a DST gap or repeats is resolved to its earlier instant (the conservative side for an issue)."""
    hours, minutes = parse_time(issue_time)
    return localize(pd.DatetimeIndex(days).normalize() + pd.Timedelta(hours=hours, minutes=minutes), zone, later=False)


def as_known(
    observations: pd.Series,
    series: FuelSeries,
    release: Release,
    days: pd.DatetimeIndex,
    issue_time: str,
    zone: str,
    max_age: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """For each local date D in `days`: the newest observation released at or before `issue_time` on D.

    Returns `(values, ages, stale_days)`. `values[i]` is the observation's value, or NaN when none is released
    yet or the newest released one is stale. `ages[i]` is D minus the last day of that observation's period, in
    whole days. Both are NaN when none is released yet or the newest released one is stale: an age past `max_age`
    would depend on how far back the observations were read, so a sub-range fetch would differ from a larger one.
    `stale_days` are the dates whose value was blanked because the age exceeded `max_age`.
    """
    days = pd.DatetimeIndex(days).normalize()
    obs = clean_observations(observations, series.id)
    values = np.full(len(days), np.nan)
    ages = np.full(len(days), np.nan)
    if len(obs) == 0 or len(days) == 0:
        return values, ages, pd.DatetimeIndex([])
    released = epoch_ns(release.instants(obs.index))
    if np.any(np.diff(released) < 0):
        raise ValueError(f"{series.id}: release instants are not in period order; check the release model")
    issued = epoch_ns(issue_instants(days, issue_time, zone))
    position = np.searchsorted(released, issued, side="right") - 1
    known = position >= 0
    picked = np.where(known, position, 0)
    last_day = series.last_days(obs.index)
    age_days = (epoch_ns(days) - epoch_ns(last_day)[picked]) // (86_400 * 10**9)
    values[known] = obs.to_numpy()[picked][known]
    ages[known] = age_days[known]
    stale = known & (age_days > max_age)
    values[stale] = np.nan
    ages[stale] = np.nan
    return values, ages, days[stale]
