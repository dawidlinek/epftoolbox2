from typing import Dict, List, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from rich.console import Console

from epftoolbox2._clock import SYSTEM, current_clock, settled_now
from epftoolbox2.logging import get_logger
from .._market_timezone import resolve as _resolve_timezone
from . import _ecmwf as ec
from . import _http
from ._open_meteo_common import run_cutoff, shift_local_days
from .base import DataSource

# Forecasts are released on ECDS (TIGGE and S2S) 48 hours after the run starts (TIGGE licence; the catalogue's
# last date was two days back when checked on 2026-10-10, and the 2026-10-08 00 UTC S2S run downloaded at 07:20
# UTC on 2026-10-10).
ECDS_EMBARGO = pd.Timedelta(hours=48)
# The extended-range part uses the newest S2S run that is at least this much older than the row's cutoff, so a
# live forecast can use exactly what a backtest uses (S2S has no real-time open counterpart).
EXTENDED_LAG = ECDS_EMBARGO
# How long after its release a run ECDS doesn't have, or only in part, counts as late rather than missing for good.
LATE_GRACE = pd.Timedelta(days=7)
MAX_HOURLY_HORIZON = 14  # control run to 360 h; d+14 ends at most 358 h after D 00 UTC in Europe
MAX_HORIZON = 43  # last S2S daily window (day 45 of a run from D-2)
POLL_S = 30.0
# Jobs kept queued on ECDS per archive and location: enough to keep the account's single slot busy without
# submitting a whole multi-year backfill at once (later months are requested as earlier ones finish).
MAX_QUEUED_JOBS = 12
# Consecutive failed polls tolerated while waiting for queued jobs. Each has asked five times over 75 s (`_ecmwf.EcdsSession`)
# and they are POLL_S apart, so an outage of about ten minutes ends the wait.
MAX_POLL_ERRORS = 5
# How often a wait for queued jobs says so.
WAIT_NOTE_S = 600.0


def _positions_by(instants: pd.DatetimeIndex) -> Dict[pd.Timestamp, np.ndarray]:
    """{instant: row positions holding it}. Grouping by the timestamps themselves rather than `asi8`, whose unit
    is nanoseconds in pandas 2 and microseconds in pandas 3."""
    return pd.Series(np.arange(len(instants)), index=instants).groupby(level=0).indices


class EcmwfForecastSource(DataSource):
    """
    ECMWF forecasts as they were issued, from 1 day to about 6 weeks ahead, for backtests and live forecasts alike.

    Row t belongs to local day D in `timezone`; its `{variable}_d+i` columns hold the forecast for the same local
    wall-clock hour i calendar days later, from one model run per day (no fallback to another run, as
    ``OpenMeteoSource(api="single_runs")``). The leads come from two products:

    - ``d+1`` .. ``d+(extended_from-1)``: hourly values of the IFS control run initialised at **D `run`:00 UTC**,
      at 0.25°, averaged over the (2·`neighbourhood`+1)² grid points around the location. Backtests read it from
      the TIGGE archive (ECDS, since 2006), live forecasts from ECMWF Open Data, which carries the same run (same
      numbers within interpolation noise: 0.3 K, 0.2 m/s, about 5 % precipitation, checked on 2026-09-22/-24 and
      10-08). Since IFS 50r1 (May 2026) the control run is the high-resolution forecast; before that it was the
      ensemble's control, a coarser model.
    - ``d+extended_from`` .. ``d+horizon``: daily means of the S2S (sub-seasonal) control run from **the newest
      run at least 2 days before D's cutoff** (D-2; before 2023-06-28 S2S ran on Mondays and Thursdays only, so
      2-5 days before), at 1.5°, for the local calendar date D+i taken as a UTC day. S2S is released 48 hours
      after the run with no live counterpart, so the 2-day lag makes a live forecast use exactly what a backtest
      uses.

    The source fixes the run nominally (D at `run`:00 UTC); when it is actually published is a model-side
    concern, handled by ``epftoolbox2.information_set`` (9 hours after the run, like ``ecmwf_ifs`` on
    Open-Meteo).

    TIGGE and S2S need a free ECMWF account with both licences accepted on ecds.ecmwf.int, and
    ``pip install 'epftoolbox2[ecmwf]'``. ECDS queues requests, one at a time per account, from minutes to hours,
    so downloads are batched one request per month and product, and every decoded run is kept in `store_dir`:
    a run is downloaded once, whatever ranges are fetched later. Requests a fetch submitted are recorded there
    too and collected by the next fetch.

    Example:
        >>> source = EcmwfForecastSource(latitude=52.23, longitude=21.01, timezone="Europe/Warsaw", horizon=7)
        >>> df = source.fetch(pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-02-01", tz="UTC"))
    """

    VARIABLES = tuple(ec.VARIABLE_PARAMS)
    DEFAULT_COLUMNS = ["temperature_2m", "wind_speed_10m", "cloud_cover", "precipitation", "net_solar_radiation"]
    BACKENDS = ("auto", "tigge", "opendata")
    SCHEMA_VERSION = 1

    # DataPipeline.save() writes api_key as ${ECMWF_DATASTORES_KEY}, the variable ecmwf-datastores-client reads.
    api_key_env = "ECMWF_DATASTORES_KEY"

    # Set by DataPipeline._bind_component_timezones() when `timezone` is left unset; never written by users.
    _pipeline_timezone: Optional[str] = None

    def __init__(
        self,
        latitude: float,
        longitude: float,
        horizon: int = 7,
        columns: Optional[List[str]] = None,
        run: str = "00",
        extended_from: int = 15,
        backend: str = "auto",
        neighbourhood: int = 1,
        timezone: Optional[str] = None,
        prefix: str = "",
        api_key: Optional[str] = None,
        store_dir: str = ".cache/ecmwf",
        strict: bool = False,
    ):
        """
        Args:
            latitude: Latitude of the location (-90 to 90).
            longitude: Longitude of the location (-180 to 180).
            horizon: Days ahead, d+1 .. d+horizon (1-43, default 7). Leads from `extended_from` on are S2S daily
                means.
            columns: Variables (default: ``DEFAULT_COLUMNS``), any of ``temperature_2m`` (°C), ``dew_point_2m``
                (°C), ``wind_speed_10m`` (km/h), ``wind_direction_10m`` (degrees, where the wind comes from),
                ``cloud_cover`` (%), ``precipitation`` (mm per hour), ``net_solar_radiation`` (W m-2, surface
                net shortwave) and ``pressure_msl`` (hPa; hourly leads only, S2S has no daily mean of it).
                Hourly precipitation and radiation are the mean rate over the run's 6-hour block that holds the
                hour ending at the row's time (the archives store 6-hourly steps).
            run: UTC hour of the run D's hourly leads come from, "00" (default, published about 07:40 UTC) or
                "12".
            extended_from: First lead taken from S2S (2-15, default 15). Leads before it are hourly from the
                medium-range control run, which reaches 15 days.
            backend: Where the hourly leads come from. "auto" (default): TIGGE for every month whose last run is
                past the 48-hour embargo, Open Data for the newer runs; rows using Open Data are returned but
                marked as not settled, so a cached pipeline re-reads them until TIGGE has them (a run already
                taken from Open Data is used instead of waiting for a queued TIGGE request). "tigge": TIGGE only;
                runs newer than 48 hours are NaN. "opendata": Open Data only (no account needed for the hourly
                leads), which reaches back to about 2025 for all variables and to 2024-02-29 for temperature,
                wind, pressure and precipitation.
            neighbourhood: Grid points (0.25°) on each side of the nearest one averaged into the hourly values
                (default 1, a 3x3 mean). A single point (0) is sensitive to small shifts of a front or cloud edge,
                which makes the TIGGE and Open Data copies of a run differ much more (24 % vs 2 % cloud cover at
                one step on 2026-10-08). S2S values are the nearest 1.5° grid point.
            timezone: Market time zone defining the local day D. None (default) inherits
                ``DataPipeline.timezone``; fetching without either raises.
            prefix: Prefix for the column names.
            api_key: ECDS API token (ecds.ecmwf.int). None (default) reads ``ECMWF_DATASTORES_KEY`` or
                ``~/.ecmwfdatastoresrc``. Not needed with ``backend="opendata"`` and ``horizon < extended_from``.
            store_dir: Directory for decoded runs and pending ECDS requests (default ".cache/ecmwf").
            strict: Raise instead of warning when settled rows have missing values.
        """
        self.latitude = latitude
        self.longitude = longitude
        self.horizon = horizon
        self.columns = list(columns) if columns else list(self.DEFAULT_COLUMNS)
        self.run = run
        self.extended_from = extended_from
        self.backend = backend
        self.neighbourhood = neighbourhood
        self.timezone = timezone
        self.prefix = prefix
        self.api_key = api_key
        self.store_dir = store_dir
        self.strict = strict

        self.session = requests.Session()
        self.console = Console()
        self.logger = get_logger("epftoolbox2.data.sources.ecmwf")
        self._ecds: Optional[ec.EcdsJobs] = None
        self._validate_config()

    # -- configuration ------------------------------------------------------

    def _validate_config(self) -> bool:
        for name, value, low, high in (("latitude", self.latitude, -90, 90), ("longitude", self.longitude, -180, 180)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")
        for name, value, low, high in (
            ("horizon", self.horizon, 1, MAX_HORIZON),
            ("extended_from", self.extended_from, 2, MAX_HOURLY_HORIZON + 1),
            ("neighbourhood", self.neighbourhood, 0, 4),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer from {low} to {high}, got {value!r}")
        if self.run not in ("00", "12"):
            raise ValueError(f'run must be "00" or "12" (TIGGE has the 00 and 12 UTC runs only), got {self.run!r}')
        if self.backend not in self.BACKENDS:
            raise ValueError(f"backend must be one of {self.BACKENDS}, got {self.backend!r}")
        if not self.columns:
            raise ValueError("At least one column must be specified")
        unknown = [c for c in self.columns if c not in ec.VARIABLE_PARAMS]
        if unknown:
            raise ValueError(f"unknown columns {unknown}; choose from {list(self.VARIABLES)}")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"columns must not repeat, got {self.columns}")
        if self.horizon >= self.extended_from:
            hourly_only = [c for c in self.columns if c in ec.HOURLY_ONLY]
            if hourly_only:
                raise ValueError(
                    f"{hourly_only} has no daily mean in S2S, so it is only available for leads below "
                    f"extended_from={self.extended_from}; drop it or use horizon < {self.extended_from}"
                )
        if self.timezone is not None:
            try:
                ZoneInfo(self.timezone)
            except (KeyError, ValueError, TypeError):
                raise ValueError(f"Invalid timezone: {self.timezone!r}")
        if not isinstance(self.prefix, str):
            raise ValueError(f"prefix must be a string, got {self.prefix!r}")
        return True

    @property
    def market_timezone(self) -> Optional[str]:
        """Resolved zone: `timezone` if set, else the one a `DataPipeline` inherited it from (`None` if neither)."""
        return _resolve_timezone(self.timezone, self)

    def _require_market_timezone(self) -> str:
        zone = self.market_timezone
        if zone is None:
            raise ValueError(
                "timezone is required: set it to your market's zone (e.g. 'Europe/Warsaw'), here or once via "
                "DataPipeline(timezone=...). It defines the local day D whose run each row uses."
            )
        return zone

    @property
    def _hourly_leads(self) -> List[int]:
        return list(range(1, min(self.horizon, self.extended_from - 1) + 1))

    @property
    def _extended_leads(self) -> List[int]:
        return list(range(self.extended_from, self.horizon + 1))

    @property
    def _label(self) -> str:
        return f"ECMWF [{self.latitude}, {self.longitude}]"

    # What is released, published or settled is judged at `settled_now` (the clock's now, never later than the machine's).
    # The wait for a queued ECDS request is on the machine's clock (`SYSTEM`), whatever clock is in use: the queue moves in
    # real time, and polls on a `FakeClock` would follow each other without a pause. Tests replace both.
    def _now(self) -> pd.Timestamp:
        return settled_now()

    def _sleep(self, seconds: float) -> None:
        SYSTEM.sleep(seconds)

    def _daily_zone(self) -> str:
        """The zone of the local day D whose run a row uses: what a cache or an archive of a pipeline without a `timezone`
        cuts days in."""
        return self._require_market_timezone()

    def output_columns(self) -> List[str]:
        """Names of the columns `fetch` returns, prefix included."""
        prefix = f"{self.prefix}_" if self.prefix else ""
        leads = self._hourly_leads + self._extended_leads
        return [f"{prefix}{column}_d+{lead}" for lead in leads for column in self.columns]

    @property
    def _store(self) -> ec.RunStore:
        return ec.RunStore(self.store_dir)

    def _ecds_jobs(self) -> ec.EcdsJobs:
        if self._ecds is None:
            self._ecds = ec.EcdsJobs(self.api_key)
        return self._ecds

    def _decode(self, messages, cells: int) -> Dict[pd.Timestamp, pd.DataFrame]:
        return ec.decode_messages(messages, self.latitude, self.longitude, cells)

    def _decode_file(self, path: str, cells: int) -> Dict[pd.Timestamp, pd.DataFrame]:
        with open(path, "rb") as handle:
            return self._decode(ec.split_messages(handle.read()), cells)

    def __del__(self):
        if getattr(self, "session", None):
            self.session.close()

    # -- fetch ----------------------------------------------------------------

    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """
        Forecast features for rows in [start, end).

        Returns:
            DataFrame with an hourly UTC index and columns ``{prefix}_{variable}_d+{i}``. Trailing rows without
            any value (runs not made or not released yet) are not returned. When some rows may still change (taken
            from Open Data while TIGGE doesn't have their run, or waiting for a run to be released),
            ``attrs["settled_until"]`` marks the first of them (see ``DataSource``).
        """
        start = start.tz_convert("UTC") if start.tzinfo else start.tz_localize("UTC")
        end = end.tz_convert("UTC") if end.tzinfo else end.tz_localize("UTC")
        if end <= start:
            raise ValueError(f"End timestamp ({end}) must be after start timestamp ({start})")
        tz = self._require_market_timezone()
        rows = pd.date_range(start.ceil("1h"), end, freq="1h", inclusive="left")
        if rows.empty:
            return pd.DataFrame()

        started = current_clock().monotonic()
        now = self._now()
        cutoff = run_cutoff(rows, tz, self.run)
        values = {
            f"{column}_d+{lead}": np.full(len(rows), np.nan)
            for lead in self._hourly_leads + self._extended_leads
            for column in self.columns
        }
        unsettled = np.asarray(cutoff > now)

        if self._hourly_leads:
            unsettled |= self._fill_hourly(rows, cutoff, now, tz, values)
        if self._extended_leads:
            unsettled |= self._fill_extended(rows, cutoff, now, tz, values)

        result = pd.DataFrame(values, index=rows)
        result.index.name = "datetime"
        filled = result.notna().any(axis=1).to_numpy()
        keep = int(np.flatnonzero(filled)[-1]) + 1 if filled.any() else 0
        # The first row that may still change, also one that isn't returned because it has no value yet.
        first_unsettled = rows[int(np.argmax(unsettled))] if unsettled.any() else None
        result, unsettled = result.iloc[:keep], unsettled[:keep]
        # The hour skipped in spring has no value on the target day: NaN by design (see shift_local_days).
        no_target = pd.DataFrame(False, index=result.index, columns=result.columns)
        for lead in self._hourly_leads:
            gap = np.asarray(shift_local_days(result.index, tz, lead).isna())
            for column in self.columns:
                no_target[f"{column}_d+{lead}"] = gap
        self._report_coverage(result, ~unsettled & np.asarray(cutoff[:keep] <= now), no_target)
        if self.prefix:
            result.columns = [f"{self.prefix}_{column}" for column in result.columns]
        if first_unsettled is not None:
            result.attrs["settled_until"] = first_unsettled.isoformat()
            self.logger.info(f"{self._label}: rows from {first_unsettled} may still change and will be fetched again")
        self.logger.info(f"{self._label}: done in {current_clock().monotonic() - started:.1f} s")
        return result

    def _fill_hourly(self, rows, cutoff, now, tz, values) -> np.ndarray:
        """Hourly leads from each day's own medium-range run; returns the rows that may still change."""
        targets = {lead: shift_local_days(rows, tz, lead) for lead in self._hourly_leads}
        lead_hours = {lead: (targets[lead] - cutoff) / pd.Timedelta(hours=1) for lead in targets}
        # Fixed by the configuration, not by this fetch's rows, so a run stored by one fetch serves every later
        # one: the last hour of D+L lies at most 24·L + 35 h after D 00 UTC (UTC-12; zones east of it need less).
        max_step = min(ec.MEDIUM_RANGE_MAX_STEP_H, 24 * self._hourly_leads[-1] + 36)
        params = sorted({p for column in self.columns for p in ec.VARIABLE_PARAMS[column]})

        inits = _positions_by(cutoff)
        tables, changing = self._medium_range_tables([i for i in inits if i <= now], max_step, params)

        unsettled = np.zeros(len(rows), dtype=bool)
        for init, positions in inits.items():
            if init in changing:
                unsettled[positions] = True
            table = tables.get(init)
            if table is None:
                continue
            for lead in self._hourly_leads:
                hours = np.asarray(lead_hours[lead][positions], dtype=float)
                hours[hours > ec.MEDIUM_RANGE_MAX_STEP_H] = np.nan
                for column, column_values in ec.hourly_values(table, hours, self.columns).items():
                    values[f"{column}_d+{lead}"][positions] = column_values
        return unsettled

    def _fill_extended(self, rows, cutoff, now, tz, values) -> np.ndarray:
        """S2S leads: daily means of the newest S2S run at least EXTENDED_LAG before each row's cutoff."""
        local_day = rows.tz_convert(tz).tz_localize(None).normalize()
        newest = (cutoff - EXTENDED_LAG).tz_localize(None).normalize()
        s2s_init = pd.DatetimeIndex([ec.latest_s2s_run(day) for day in newest])
        windows = {
            lead: np.asarray((local_day + pd.Timedelta(days=lead) - s2s_init).days) for lead in self._extended_leads
        }
        # Fixed by the configuration: the run is at most 5 days before D (the 2-day lag, then back to a Monday or
        # Thursday before 2023-06-28), so the day D+horizon is window horizon + 5 at most.
        max_window = min(ec.S2S_MAX_WINDOW, self.horizon + 5)
        params = sorted({p for column in self.columns for p in ec.VARIABLE_PARAMS[column]})

        inits = _positions_by(s2s_init.tz_localize("UTC"))
        tables, changing = self._extended_tables(list(inits), max_window, params, now)

        unsettled = np.zeros(len(rows), dtype=bool)
        for init, positions in inits.items():
            if init in changing:
                unsettled[positions] = True
            table = tables.get(init)
            if table is None:
                continue
            for lead in self._extended_leads:
                daily = ec.daily_values(table, windows[lead][positions], self.columns)
                for column, column_values in daily.items():
                    values[f"{column}_d+{lead}"][positions] = column_values
        return unsettled

    # -- medium range: TIGGE and Open Data ------------------------------------

    def _medium_range_tables(
        self, inits: Sequence[pd.Timestamp], max_step: int, params: Sequence[str]
    ) -> Tuple[Dict[pd.Timestamp, pd.DataFrame], Set[pd.Timestamp]]:
        """{init: run table} for the runs that can be had, and the runs whose values may still change."""
        store, now = self._store, self._now()
        point = ec.point_key(self.latitude, self.longitude, self.neighbourhood)
        tables: Dict[pd.Timestamp, pd.DataFrame] = {}
        changing: Set[pd.Timestamp] = set()
        earliest = ec.OPENDATA_START if self.backend == "opendata" else ec.TIGGE_START
        remaining = {i for i in inits if i >= earliest}

        if self.backend in ("auto", "tigge"):
            for init in sorted(remaining):
                table = store.read("tigge", point, init, max_step, params)
                if table is not None:
                    tables[init] = table
            remaining -= set(tables)
            released = {i for i in remaining if i + ECDS_EMBARGO <= now}
            eligible = released if self.backend == "tigge" else {i for i in released if self._month_released(i, now)}
            fallback = {}
            if self.backend == "auto":
                for init in eligible:
                    table = store.read("opendata", point, init, max_step, params)
                    if table is not None:
                        fallback[init] = table
            if eligible:
                got, waiting = self._ecds_runs(
                    "tigge", sorted(eligible), set(eligible) - set(fallback), params, max_step, point
                )
                tables.update({**fallback, **got})
                changing |= waiting | (set(fallback) - set(got))
            remaining -= eligible
            if self.backend == "auto":
                # A hole in TIGGE doesn't take away what a live forecast read from Open Data.
                for init, table in tables.items():
                    if init >= ec.OPENDATA_START and not ec.is_complete(table, "tigge", params, max_step):
                        copy = store.read("opendata", point, init, max_step, params)
                        if copy is not None and len(copy) > len(table):
                            tables[init] = copy
            if self.backend == "tigge":
                changing |= remaining  # not released yet
                remaining = set()

        if remaining:
            got, partial = self._opendata_runs(sorted(remaining), max_step, params, point)
            tables.update(got)
            changing |= partial
            if self.backend == "auto":
                # Taken from Open Data, or missing there: either way TIGGE will have the run once its month is out.
                changing |= remaining
            else:
                # A run Open Data doesn't have yet may still be published (about 7.5 hours after it starts).
                changing |= {i for i in remaining - set(got) if i + pd.Timedelta(days=1) > now}
        return tables, changing

    def _month_released(self, init: pd.Timestamp, now: pd.Timestamp) -> bool:
        """Whether the last run of `init`'s month (at the same hour) is past the ECDS embargo: "auto" asks TIGGE
        for whole months only, so a live pipeline doesn't wait for a queued request every day."""
        last = (init + pd.offsets.MonthEnd(0)).normalize() + pd.Timedelta(hours=init.hour)
        return last + ECDS_EMBARGO <= now

    def _opendata_runs(
        self, inits: Sequence[pd.Timestamp], max_step: int, params: Sequence[str], point: str
    ) -> Tuple[Dict[pd.Timestamp, pd.DataFrame], Set[pd.Timestamp]]:
        """Runs from Open Data, and the ones that were only partly published: those are used for this fetch but
        not stored, so the next fetch reads them again."""
        store, now = self._store, self._now()
        client = ec.OpenDataClient(self.session, self.logger, self._now)
        steps = list(range(0, max_step + 1, ec.STEP_H))
        out, partial = {}, set()
        for init in inits:
            table = store.read("opendata", point, init, max_step, params)
            if table is None:
                self.logger.info(
                    f"{self._label}: Open Data run {init:%Y-%m-%d %H}z ({len(params)} fields x {len(steps)} steps)"
                )
                fetched = client.fetch_run(init, params, steps)
                if fetched is None:
                    self.logger.info(f"{self._label}: Open Data has no run {init:%Y-%m-%d %H}z")
                    continue
                messages, complete = fetched
                decoded = self._decode(messages, self.neighbourhood)
                table = decoded.get(init, pd.DataFrame(columns=ec.TABLE_COLUMNS))
                if complete or init + pd.Timedelta(days=1) <= now:
                    store.write("opendata", point, init, max_step, params, table)
                else:
                    self.logger.info(f"{self._label}: Open Data run {init:%Y-%m-%d %H}z is only partly published")
                    partial.add(init)
            out[init] = table
        return out, partial

    # -- extended range: S2S ----------------------------------------------------

    def _extended_tables(
        self, inits: Sequence[pd.Timestamp], max_window: int, params: Sequence[str], now: pd.Timestamp
    ) -> Tuple[Dict[pd.Timestamp, pd.DataFrame], Set[pd.Timestamp]]:
        store = self._store
        point = ec.point_key(self.latitude, self.longitude, 0)
        max_step = 24 * (max_window + 1)
        tables = {}
        inits = [i for i in inits if i >= ec.S2S_START]
        for init in inits:
            table = store.read("s2s", point, init, max_step, params)
            if table is not None:
                tables[init] = table
        missing = set(inits) - set(tables)
        released = {i for i in missing if i + ECDS_EMBARGO <= now}
        changing = missing - released
        if released:
            got, waiting = self._ecds_runs("s2s", sorted(released), released, params, max_step, point)
            tables.update(got)
            changing |= waiting
        return tables, changing

    # -- ECDS requests ----------------------------------------------------------

    def _requests_for(self, archive: str, inits: Sequence[pd.Timestamp], params: Sequence[str], max_step: int):
        """ECDS requests covering `inits`, one per month (and, for S2S, per kind of field)."""
        by_month: Dict[Tuple[int, int], List[pd.Timestamp]] = {}
        for init in inits:
            by_month.setdefault((init.year, init.month), []).append(init)
        out = []
        for (year, month), month_inits in sorted(by_month.items()):
            common = {
                "origin": "ecmwf",
                "forecast_type": "control_forecast",
                "level_type": "single_level",
                "year": f"{year}",
                "month": f"{month:02d}",
                "day": sorted({f"{i.day:02d}" for i in month_inits}),
                "data_format": "grib",
            }
            if archive == "tigge":
                pad = (self.neighbourhood + 1) * ec.GRID_STEP_DEG
                request = {
                    **common,
                    "time": f"{self.run}:00",
                    "variable": [ec.ECDS_VARIABLES[p] for p in params],
                    "leadtime_hour": [str(s) for s in range(0, max_step + 1, ec.STEP_H)],
                    "area": self._area(pad),
                    "grid": "0.25/0.25",
                }
                out.append(("tigge-forecasts", request, list(params), month_inits))
                continue
            area = self._area(1.5)
            last_window = max_step // 24 - 1
            kinds = (
                (ec.S2S_WINDOW_PARAMS, [f"{24 * k}_{24 * k + 24}" for k in range(last_window + 1)]),
                (ec.S2S_6H_PARAMS, [str(s) for s in range(0, max_step + 1, 6)]),
                (ec.S2S_24H_PARAMS, [str(s) for s in range(0, max_step + 1, 24)]),
            )
            for kind_params, leadtimes in kinds:
                chosen = [p for p in params if p in kind_params]
                if chosen:
                    request = {
                        **common,
                        "time": "00:00",
                        "variable": [ec.ECDS_VARIABLES[p] for p in chosen],
                        "leadtime_hour": leadtimes,
                        "area": area,
                    }
                    out.append(("s2s-forecasts", request, chosen, month_inits))
        return out

    def _area(self, pad: float) -> List[float]:
        north = min(90.0, np.ceil((self.latitude + pad) / ec.GRID_STEP_DEG) * ec.GRID_STEP_DEG)
        south = max(-90.0, np.floor((self.latitude - pad) / ec.GRID_STEP_DEG) * ec.GRID_STEP_DEG)
        west = np.floor((self.longitude - pad) / ec.GRID_STEP_DEG) * ec.GRID_STEP_DEG
        east = np.ceil((self.longitude + pad) / ec.GRID_STEP_DEG) * ec.GRID_STEP_DEG
        return [float(north), float(west), float(south), float(east)]

    def _ecds_runs(
        self,
        archive: str,
        inits: Sequence[pd.Timestamp],
        wait_for: Set[pd.Timestamp],
        params: Sequence[str],
        max_step: int,
        point: str,
    ) -> Tuple[Dict[pd.Timestamp, pd.DataFrame], Set[pd.Timestamp]]:
        """Runs from TIGGE or S2S: read from the store, else collected from earlier jobs, else requested.

        Waits until every run in `wait_for` is stored or its request has failed; the other runs are returned only
        if they are already stored. Returns the tables and the runs that may still arrive or change (queued, failed for a
        reason worth retrying, or in the archive only in part so far), which a later fetch collects.
        """
        store = self._store

        def stored() -> Dict[pd.Timestamp, pd.DataFrame]:
            return {i: t for i in inits if (t := store.read(archive, point, i, max_step, params)) is not None}

        # Runs a finished job didn't contain in full: asked for again by a later fetch, not by this one.
        short = self._collect_jobs(archive, point)
        since_note, errors = WAIT_NOTE_S, 0
        while True:
            tables = stored()
            missing = [i for i in inits if i not in tables]
            if missing:
                self._submit_missing(archive, point, [i for i in missing if i not in short], params, max_step)
            pending, retry, lost = self._covered_by_jobs(archive, point, params, max_step)
            # Runs still to come in this fetch: queued, or not requested yet because of MAX_QUEUED_JOBS.
            waiting = {
                i for i in missing if i in wait_for and i not in retry | lost and (i in pending or i not in short)
            }
            if not waiting:
                for init in missing:
                    parts = [store.parts(archive, point, init, max_step, params)[0], *short.get(init, [])]
                    parts = [part for part in parts if len(part)]
                    if init in short and parts:
                        tables[init] = pd.concat(parts, ignore_index=True)
                # Everything not stored may still arrive (queued, failed for now, or not in a download yet),
                # except what ECMWF reported lost.
                return tables, {i for i in missing if i not in lost or i in short}
            if since_note >= WAIT_NOTE_S:
                queued = len(waiting & pending)
                self.logger.info(
                    f"{self._label}: waiting for {len(waiting)} {archive} runs ({queued} in queued ECDS requests, "
                    "the rest requested as those finish); ECDS works through one request per account at a time, "
                    f"which can take hours. Stopping is safe: the requests stay queued in {self.store_dir} and the "
                    "next fetch collects them."
                )
                since_note = 0.0
            _http.pause(POLL_S, f"{len(waiting)} queued {archive} runs", self._label, self._sleep)
            since_note += POLL_S
            try:
                for init, parts in self._collect_jobs(archive, point).items():
                    short.setdefault(init, []).extend(parts)
                errors = 0
            except (requests.RequestException, OSError) as error:
                errors += 1
                if errors > MAX_POLL_ERRORS or not _http.is_unavailable(error):
                    raise
                self.logger.warning(f"{self._label}: checking ECDS failed ({error}); trying again")

    def _job_entries(self, archive: str, point: str):
        for job_id, entry in self._store.jobs().items():
            if entry.get("archive") == archive and entry.get("point") == point:
                yield job_id, entry

    def _covered_by_jobs(
        self, archive: str, point: str, params: Sequence[str], max_step: int
    ) -> Tuple[Set[pd.Timestamp], Set[pd.Timestamp], Set[pd.Timestamp]]:
        """Runs in this point's jobs that ask for at least `params` up to `max_step`: queued (an S2S run is queued
        while any of its per-kind requests is), failed for now, and reported lost by ECMWF."""
        pending, retry, lost = set(), set(), set()
        for _, entry in self._job_entries(archive, point):
            if entry["max_step"] < max_step or not set(params) <= set(entry["all_params"]):
                continue
            inits = {pd.Timestamp(i) for i in entry["inits"]}
            if entry["state"] == "pending":
                pending |= inits
            elif entry.get("permanent"):
                lost |= inits
            else:
                retry |= inits
        return pending, retry, lost

    def _submit_missing(self, archive, point, missing, params, max_step) -> None:
        """Request the runs in `missing` no queued job covers and no recent failure blocks (one request per
        month, and for S2S per kind of field)."""
        pending, retry, lost = self._covered_by_jobs(archive, point, params, max_step)
        todo = [i for i in missing if i not in pending | retry | lost]
        queued = sum(1 for _, entry in self._job_entries(archive, point) if entry["state"] == "pending")
        if not todo or queued >= MAX_QUEUED_JOBS:
            return
        jobs, now = self._ecds_jobs(), self._now()
        requests_ = self._requests_for(archive, todo, params, max_step)
        for collection, request, chosen, month_inits in requests_[: MAX_QUEUED_JOBS - queued]:
            job_id = jobs.submit(collection, request)
            self.logger.info(
                f"{self._label}: requested {collection} {request['year']}-{request['month']} "
                f"({len(request['day'])} runs: {', '.join(chosen)}) as ECDS job {job_id}"
            )
            self._store.update_job(
                job_id,
                {
                    "archive": archive,
                    "point": point,
                    "inits": [i.isoformat() for i in month_inits],
                    "params": list(chosen),
                    "all_params": list(params),
                    "max_step": max_step,
                    "cells": self.neighbourhood if archive == "tigge" else 0,
                    "state": "pending",
                    "submitted": now.isoformat(),
                },
            )

    def _collect_jobs(self, archive: str, point: str) -> Dict[pd.Timestamp, List[pd.DataFrame]]:
        """Store the runs of finished jobs; keep failures for a day before they may be retried, or a week when
        ECMWF reports the data lost (e.g. a damaged MARS tape). Returns the runs a finished job didn't contain in full and
        that are too recent to be called missing for good, with what it had of them: for this fetch, not for the store."""
        store, now = self._store, self._now()
        short: Dict[pd.Timestamp, List[pd.DataFrame]] = {}

        def young(init: pd.Timestamp) -> bool:
            return init + ECDS_EMBARGO + LATE_GRACE > now

        for job_id, entry in list(self._job_entries(archive, point)):
            if entry["state"] == "failed":
                if pd.Timestamp(entry["retry_after"]) <= now:
                    store.update_job(job_id, None)
                continue
            state, message = self._ecds_jobs().state(job_id)
            if state == "pending":
                continue
            if state == "gone":
                self.logger.warning(f"{self._label}: ECDS no longer has job {job_id}; its runs will be requested again")
                store.update_job(job_id, None)
                continue
            if state == "failed":
                permanent = ec.is_permanent_failure(message, young=any(young(pd.Timestamp(i)) for i in entry["inits"]))
                retry = now + pd.Timedelta(days=7 if permanent else 1)
                self.logger.warning(
                    f"{self._label}: ECDS job {job_id} ({archive}, runs {entry['inits'][0][:10]} to "
                    f"{entry['inits'][-1][:10]}) failed; it may be requested again after {retry:%Y-%m-%d %H:%M} UTC. "
                    f"{message}"
                )
                entry = {**entry, "state": "failed", "permanent": permanent, "error": message}
                store.update_job(job_id, {**entry, "retry_after": retry.isoformat()})
                continue
            target = store.root / f"{job_id}.grib"
            try:
                if not self._ecds_jobs().download(job_id, str(target)):
                    self.logger.warning(f"{self._label}: results of ECDS job {job_id} expired; requesting them again")
                    store.update_job(job_id, None)
                    continue
                decoded = self._decode_file(str(target), entry["cells"])
            finally:
                target.unlink(missing_ok=True)
            for iso in entry["inits"]:
                init = pd.Timestamp(iso)
                table = decoded.get(init, pd.DataFrame(columns=ec.TABLE_COLUMNS))
                if young(init) and not ec.is_complete(table, archive, entry["params"], entry["max_step"]):
                    short.setdefault(init, []).append(table)  # the rest may still be on its way: ask again next time
                    continue
                store.write(archive, point, init, entry["max_step"], entry["params"], table)
            store.update_job(job_id, None)
        return short

    # -- coverage ----------------------------------------------------------------

    def _report_coverage(self, result: pd.DataFrame, settled: np.ndarray, no_target: pd.DataFrame) -> None:
        """Warn (or raise under `strict`) about missing values in settled rows, other than hours that don't exist."""
        rows = result[settled]
        if rows.empty:
            return
        expected = no_target[settled]
        missing = (rows.isna() & ~expected).sum() / (~expected).sum().clip(lower=1)
        incomplete = missing[missing > 0]
        if incomplete.empty:
            return
        lines = [f"  {column}: {share:.1%} missing" for column, share in incomplete.items()]
        message = (
            f"{self._label}: {len(incomplete)} of {len(missing)} columns have missing values in {len(rows)} settled "
            "rows (runs absent from the archive, failed ECDS requests, or leads beyond a run):\n" + "\n".join(lines)
        )
        if self.strict:
            raise ValueError(message)
        self.logger.warning(message)

    def get_cache_config(self) -> dict:
        return {
            "source_type": "ecmwf_forecast",
            "schema_version": self.SCHEMA_VERSION,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "timezone": self._require_market_timezone(),
            "horizon": self.horizon,
            "columns": sorted(self.columns),
            "run": self.run,
            "extended_from": self.extended_from,
            "backend": self.backend,
            "neighbourhood": self.neighbourhood,
            "prefix": self.prefix,
        }
