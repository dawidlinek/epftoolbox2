"""Fuel, carbon and FX prices as known at the forecast's issue time.

Each column holds, on every row of the market's local day D, the newest observation of its series that was
released at or before `issue_time` on D, so the columns are leak-free without a `_d-k` shift. See
`FuelSource` and the docs page `data-sources/fuel`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import requests

from epftoolbox2._clock import settled_now
from epftoolbox2.logging import get_logger

from .._market_timezone import require as _require_timezone
from .._market_timezone import resolve as _resolve_timezone
from . import _fuel
from ._fuel import FuelSeries, FuelSourceError, Http, Release, as_known
from ._fuel.spec import check_zone, parse_time
from .base import DataSource
from .calendar import _grid_step, _local_grid, _to_utc

SCHEMA_VERSION = 1
# Extra days of observations read before the first day, on top of the longest staleness limit, so that a fetch of a
# sub-range finds the same newest released observation as a fetch of a larger range (a monthly period is up to 31
# days long, and its value is never used later than `max_age` days after its last day).
LOOKBACK_MARGIN_DAYS = 40
# How long rows stay unsettled for a revisable series (vintage "latest_revision"), by period.
_REVISION_DEFAULT_DAYS = {"day": 7, "month": 120}
# How long rows stay unsettled for a series that is published once ("snapshot"): its value can still be late on the provider's
# side (a mirror behind its exchange), and a row read before it came holds the previous one.
_LATE_DAYS = 7

__all__ = ["FuelSource", "FuelSourceError", "Release", "series_catalogue"]


def series_catalogue() -> pd.DataFrame:
    """The series `FuelSource` offers: id, provider, unit, period, history start, default release and staleness
    limit, vintage and description."""
    rows = []
    for series in _fuel.CATALOGUE.values():
        rows.append(
            {
                "id": series.id,
                "provider": series.provider,
                "unit": series.unit,
                "period": series.period,
                "history": series.history,
                "release": series.release.describe(),
                "max_age": series.max_age,
                "vintage": series.vintage,
                "description": series.description,
            }
        )
    return pd.DataFrame(
        rows, columns=["id", "provider", "unit", "period", "history", "release", "max_age", "vintage", "description"]
    )


class FuelSource(DataSource):
    """Fuel, carbon and FX prices, each as known at `issue_time` on the market's local day D.

    **What a column holds.** `{prefix}_{series}` on every row of local day D (in the market zone) is the newest
    observation of the series whose release instant is at or before `issue_time` on D. Days without a new
    release (weekends, holidays, the January EUA break, the rest of a month) carry the newest released value, and
    `{prefix}_{series}_age` says how old it is: D minus the last day of the observation's period, in days. Once the
    age exceeds the series' `max_age` the value is NaN (with a warning) until a newer one is released, so a feed
    that stops is never carried forward for ever.

    **Why no `_d-1`.** The release model of each series (`series_catalogue()`, `release=`) says from which instant
    an observation counts as known; the column is built from it, so it is usable unshifted. Its availability rule
    (`information_set.source_rules`) is `Availability.published(issue_time, 0)` in the market zone: a model issued
    earlier than this source's `issue_time` is refused. `x_d-1` holds the value as known at the issue time on D-1,
    and a lead `x_d+1` (LagTransformer with a negative lag) the value as known on D+1, which is refused.

    **Release models are assumptions.** The defaults are conservative: the latest plausible release, measured on
    the dates their notes give. They assume today's publication practice also held in the past. A provider that
    publishes later than its model says makes a backtest see a value too early, so tighten a model only with
    first-seen times measured over weeks (`release=` overrides are logged and recorded in the rule's note).

    **Units.** Native units, never converted (see the `unit` column of `series_catalogue()`). Convert with the
    `ecb_*` series, e.g. in `FuelCostTransformer`.

    **Revisions.** Providers marked `latest_revision` may restate history, and any provider can be late; the recent rows
    are reported as not settled (`df.attrs["settled_until"]`), so the cache refetches them.

    Args:
        series: Series ids from `series_catalogue()`, e.g. `["the_gas", "eua_auction", "ecb_usd"]`.
        issue_time: Wall-clock time "HH:MM" in the market zone at which the forecast is issued. Must not be later
            than the model's `InformationSet` issue time.
        timezone: Market zone whose local days D the rows belong to. None (default) inherits
            `DataPipeline.timezone`; standalone use needs it.
        freq: Row spacing ("1h", "15min", or "1D" for daily-row models); every row of D carries D's value.
        prefix: Column prefix; columns are `{prefix}_{series}` (no prefix: `{series}`).
        age: Also emit `{prefix}_{series}_age` (days).
        max_age: Staleness limit in days: None (each series' default), one int for all, or a dict by series id.
        release: Per-series overrides of the release model, e.g.
            `{"the_gas": {"days_after": 1, "time": "11:00", "zone": "Europe/Berlin"}}` (fields of `Release`).
    """

    # Set by DataPipeline._bind_component_timezones() when `timezone` is left unset; never written by users.
    _pipeline_timezone: Optional[str] = None

    def __init__(
        self,
        series: Union[str, List[str]],
        issue_time: str = "11:45",
        timezone: Optional[str] = None,
        freq: str = "1h",
        prefix: str = "fuel",
        age: bool = True,
        max_age: Union[None, int, Dict[str, int]] = None,
        release: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.series = [series] if isinstance(series, str) else list(series)
        self.issue_time = issue_time
        self.timezone = timezone
        self.freq = freq
        self.prefix = prefix
        self.age = age
        self.max_age = dict(max_age) if isinstance(max_age, dict) else max_age
        self.release = {k: dict(v) for k, v in release.items()} if release else None
        self.session = requests.Session()
        self.logger = get_logger(__name__)
        self._validate_config()

    def __del__(self):
        session = getattr(self, "session", None)
        if session is not None:
            try:
                session.close()
            except Exception:  # noqa: BLE001 - closing at interpreter exit
                pass

    # -- configuration ------------------------------------------------------------------------------------------

    def _validate_config(self) -> bool:
        if not self.series:
            raise ValueError("FuelSource: give at least one series (see series_catalogue())")
        unknown = [s for s in self.series if s not in _fuel.CATALOGUE]
        if unknown:
            raise ValueError(f"FuelSource: unknown series {unknown}. Known: {sorted(_fuel.CATALOGUE)}")
        if len(set(self.series)) != len(self.series):
            raise ValueError(f"FuelSource: a series is listed twice in {self.series}")
        if not isinstance(self.issue_time, str):
            raise ValueError(f"FuelSource: issue_time must be a 'HH:MM' string, got {self.issue_time!r}")
        parse_time(self.issue_time)
        if self.timezone is not None:
            check_zone(self.timezone)
        self._step = _grid_step(self.freq)
        if not isinstance(self.prefix, str) or (self.prefix and not self.prefix.replace("_", "").isalnum()):
            raise ValueError(f"FuelSource: prefix must be a plain identifier, got {self.prefix!r}")
        if not isinstance(self.age, bool):
            raise ValueError(f"FuelSource: age must be True or False, got {self.age!r}")
        self._max_ages = self._resolve_max_ages()
        self._releases = self._resolve_releases()
        return True

    def _resolve_max_ages(self) -> Dict[str, int]:
        value = self.max_age
        if isinstance(value, dict):
            unknown = sorted(set(value) - set(self.series))
            if unknown:
                raise ValueError(f"FuelSource: max_age names series that are not requested: {unknown}")
        out = {}
        for sid in self.series:
            limit = value.get(sid, _fuel.CATALOGUE[sid].max_age) if isinstance(value, dict) else value
            if limit is None:
                limit = _fuel.CATALOGUE[sid].max_age
            if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit < 1:
                raise ValueError(f"FuelSource: max_age for {sid!r} must be a positive number of days, got {limit!r}")
            out[sid] = int(limit)
        return out

    def _resolve_releases(self) -> Dict[str, Release]:
        overrides = self.release or {}
        unknown = sorted(set(overrides) - set(self.series))
        if unknown:
            raise ValueError(f"FuelSource: release names series that are not requested: {unknown}")
        return {sid: _fuel.CATALOGUE[sid].release.with_overrides(overrides.get(sid)) for sid in self.series}

    @property
    def market_timezone(self) -> str:
        """`timezone` if set, else the zone a DataPipeline bound; raises without either."""
        return _require_timezone(_resolve_timezone(self.timezone, self), "FuelSource.timezone")

    def _daily_zone(self) -> str:
        """The zone a day's value belongs to: what a cache or an archive of a pipeline without a `timezone` cuts days in."""
        return self.market_timezone

    def column_name(self, series_id: str) -> str:
        return f"{self.prefix}_{series_id}" if self.prefix else series_id

    def output_columns(self) -> List[str]:
        names = []
        for sid in self.series:
            names.append(self.column_name(sid))
            if self.age:
                names.append(f"{self.column_name(sid)}_age")
        return names

    def series_specs(self) -> List[FuelSeries]:
        return [_fuel.CATALOGUE[sid] for sid in self.series]

    def release_of(self, series_id: str) -> Release:
        return self._releases[series_id]

    # -- fetching -----------------------------------------------------------------------------------------------

    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        zone = self.market_timezone
        index, _local, codes, dates = _local_grid(start, end, self._step, zone)
        frame = pd.DataFrame(index=index)
        if len(index) == 0:
            for name in self.output_columns():
                frame[name] = pd.Series(dtype=float)
            return frame
        longest = max(self._max_ages.values())
        since = dates.min() - pd.Timedelta(days=longest + LOOKBACK_MARGIN_DAYS)
        until = dates.max()
        http = Http(self.session, self.logger)
        observations: Dict[str, pd.Series] = {}
        by_provider: Dict[str, List[FuelSeries]] = {}
        for spec in self.series_specs():
            by_provider.setdefault(spec.provider, []).append(spec)
        for name, specs in by_provider.items():
            provider = _fuel.PROVIDERS[name]
            got = provider.fetch(http, specs, since, until)
            missing = [s.id for s in specs if s.id not in got]
            if missing:
                raise FuelSourceError(f"FuelSource: provider {name!r} returned nothing for {missing}")
            observations.update({s.id: got[s.id] for s in specs})
            if provider.attribution:
                self.logger.info(f"FuelSource: data from {provider.attribution}")

        settled: Optional[pd.Timestamp] = None
        for spec in self.series_specs():
            values, ages, stale = as_known(
                observations[spec.id],
                spec,
                self._releases[spec.id],
                dates,
                self.issue_time,
                zone,
                self._max_ages[spec.id],
            )
            if len(stale):
                self.logger.warning(
                    f"FuelSource: {spec.id}: newest released value older than {self._max_ages[spec.id]} days on "
                    f"{len(stale)} day(s) ({stale.min():%Y-%m-%d} to {stale.max():%Y-%m-%d}); set to NaN"
                )
            name = self.column_name(spec.id)
            frame[name] = values[codes]
            if self.age:
                frame[f"{name}_age"] = ages[codes]
            boundary = self._unsettled_from(spec, dates, ages, zone)
            if boundary is not None and (settled is None or boundary < settled):
                settled = boundary
        if settled is not None and settled < _to_utc(end):
            frame.attrs["settled_until"] = settled.isoformat()
        return frame

    def _unsettled_from(
        self, spec: FuelSeries, dates: pd.DatetimeIndex, ages: np.ndarray, zone: str
    ) -> Optional[pd.Timestamp]:
        """The first instant from which this series' rows may still change: a revisable series' rows whose observation is
        recent enough to be restated, any other's recent enough for a late observation to come in. Read on `settled_now`, so a
        clock ahead of the machine's settles nothing early."""
        if spec.vintage == "latest_revision":
            window = spec.revision_days or _REVISION_DEFAULT_DAYS[spec.period]
        else:
            window = _LATE_DAYS
        cutoff = settled_now().tz_convert(zone).tz_localize(None).normalize() - pd.Timedelta(days=window)
        recent = dates >= cutoff
        if not recent.any():
            return None
        first = dates[recent].min()
        return pd.Timestamp(first).tz_localize(zone, ambiguous=True, nonexistent="shift_backward").tz_convert("UTC")

    def get_cache_config(self) -> Dict[str, Any]:
        return {
            "source_type": "fuel",
            "series": list(self.series),
            "issue_time": self.issue_time,
            "zone": self.market_timezone,
            "freq": self.freq,
            "prefix": self.prefix,
            "age": self.age,
            "max_age": dict(self._max_ages),
            "release": {sid: self._releases[sid].to_dict() for sid in self.series},
            "schema_version": SCHEMA_VERSION,
        }
