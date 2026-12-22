"""Internals of EcmwfForecastSource: GRIB decoding, the per-run store, the Open Data and ECDS clients, and the
evaluation of one model run at the valid times a row needs.

Everything here works on a *run table*: the decoded fields of one model run at one point, as a DataFrame with
columns ``param`` (GRIB short name), ``start`` and ``end`` (hours after the run's initialisation; equal for an
instantaneous field) and ``value`` in canonical units (°C, hPa, %, mm, J m-2, m s-1, see ``canonical``). Archive
specifics stop at decoding: the evaluation never needs to know which archive a run came from.
"""

import itertools
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import requests

from . import _http

# Output variable -> GRIB short names it is computed from.
VARIABLE_PARAMS: Dict[str, Tuple[str, ...]] = {
    "temperature_2m": ("2t",),
    "dew_point_2m": ("2d",),
    "wind_speed_10m": ("10u", "10v"),
    "wind_direction_10m": ("10u", "10v"),
    "cloud_cover": ("tcc",),
    "precipitation": ("tp",),
    "net_solar_radiation": ("ssr",),
    "pressure_msl": ("msl",),
}
# S2S stores mean sea level pressure only as one instant per day (00 UTC), which is no daily mean.
HOURLY_ONLY = frozenset({"pressure_msl"})
ACCUMULATED = frozenset({"tp", "ssr"})

# GRIB short name -> ECDS variable name (TIGGE and S2S use the same names).
ECDS_VARIABLES: Dict[str, str] = {
    "2t": "2_m_temperature",
    "2d": "2_m_dewpoint_temperature",
    "10u": "10_m_u_component_of_wind",
    "10v": "10_m_v_component_of_wind",
    "tcc": "total_cloud_cover",
    "tp": "total_precipitation",
    "ssr": "surface_net_solar_radiation",
    "msl": "mean_sea_level_pressure",
}

# How S2S stores each field: daily means as 24 h windows, 6-hourly instants/accumulations, or 24-hourly.
S2S_WINDOW_PARAMS = ("2t", "2d", "tcc")
S2S_6H_PARAMS = ("10u", "10v", "tp")
S2S_24H_PARAMS = ("ssr",)

STEP_H = 6  # TIGGE has 6-hourly steps only; Open Data's 3-hourly ones are not used so that both agree
MEDIUM_RANGE_MAX_STEP_H = 360
S2S_MAX_WINDOW = 45  # last daily window 1080-1104 h
S2S_DAILY_FROM = pd.Timestamp("2023-06-28")  # earlier S2S runs are Mondays and Thursdays only
TIGGE_START = pd.Timestamp("2006-10-01", tz="UTC")
S2S_START = pd.Timestamp("2015-01-01", tz="UTC")
OPENDATA_START = pd.Timestamp("2024-02-29", tz="UTC")  # first 0.25° run on the AWS mirror
GRID_STEP_DEG = 0.25

TABLE_COLUMNS = ["param", "start", "end", "value"]
# Part of the store's path: bump it when decoding changes (units, neighbourhood, steps), so runs decoded the old
# way are downloaded again rather than served.
STORE_VERSION = 1


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def canonical(param: str, units: str, values: np.ndarray) -> np.ndarray:
    """Values of `param` given in GRIB `units` -> the canonical unit of that param.

    The archives disagree on units for the same field (Open Data: tp in m, tcc as 0-1; TIGGE/S2S: tp in kg m-2,
    tcc in %), so the conversion goes by the units each message declares, never by archive. An unknown unit raises:
    a silently wrong factor would look like a plausible number.
    """
    rules = {
        "2t": {"K": lambda v: v - 273.15},
        "2d": {"K": lambda v: v - 273.15},
        "msl": {"Pa": lambda v: v / 100.0},
        "tcc": {"%": lambda v: v, "(0 - 1)": lambda v: v * 100.0, "1": lambda v: v * 100.0},
        "tp": {"m": lambda v: v * 1000.0, "kg m**-2": lambda v: v},
        "ssr": {"J m**-2": lambda v: v},
        "10u": {"m s**-1": lambda v: v},
        "10v": {"m s**-1": lambda v: v},
    }
    convert = rules.get(param, {}).get(units)
    if convert is None:
        raise ValueError(f"unexpected units {units!r} for GRIB parameter {param!r}")
    return convert(np.asarray(values, dtype=float))


# ---------------------------------------------------------------------------
# GRIB decoding
# ---------------------------------------------------------------------------


def import_eccodes():
    """`eccodes`, or an ImportError that says how to get it.

    The package installs everywhere, but needs the ecCodes C library: its Windows wheels bundle it, on Linux and
    macOS it comes from the `eccodeslib` wheel, which free-threaded builds don't have. Without the library
    `import eccodes` raises RuntimeError, not ImportError.
    """
    try:
        import eccodes  # noqa: PLC0415
    except (ImportError, RuntimeError, OSError) as error:
        raise ImportError(
            "EcmwfForecastSource needs eccodes to read GRIB files: pip install 'epftoolbox2[ecmwf]'. On free-threaded "
            "Python (e.g. 3.14t), which has no eccodeslib wheel, install the ecCodes library itself (apt install "
            "libeccodes0, brew install eccodes) and pip install ecmwf-datastores-client eccodes. Import failed "
            f"with: {error}"
        ) from error
    return eccodes


def _neighbourhood(
    lats: np.ndarray, lons: np.ndarray, latitude: float, longitude: float, cells: int, di: float, dj: float
):
    """Indices of the grid points within `cells` grid steps of the grid point nearest to (latitude, longitude)."""
    dlon = (lons - longitude + 180.0) % 360.0 - 180.0
    nearest = int(np.argmin((lats - latitude) ** 2 + (dlon * np.cos(np.deg2rad(latitude))) ** 2))
    if cells == 0:
        return np.array([nearest])
    lat0, lon0 = lats[nearest], lons[nearest]
    dlon0 = np.abs((lons - lon0 + 180.0) % 360.0 - 180.0)
    keep = (np.abs(lats - lat0) <= cells * dj + 1e-6) & (dlon0 <= cells * di + 1e-6)
    return np.flatnonzero(keep)


def decode_messages(
    messages: Iterable[bytes], latitude: float, longitude: float, cells: int
) -> Dict[pd.Timestamp, pd.DataFrame]:
    """GRIB messages -> {run init: run table} at the point: the mean over the grid points within `cells` steps of
    the nearest one (0 = the nearest point only). A point with a missing value makes the mean NaN."""
    eccodes = import_eccodes()
    records: Dict[pd.Timestamp, List[Tuple[str, int, int, float]]] = {}
    cached_geometry: Dict[tuple, np.ndarray] = {}
    for message in messages:
        handle = eccodes.codes_new_from_message(message)
        try:
            param = eccodes.codes_get(handle, "shortName")
            if param not in ECDS_VARIABLES:
                continue
            date, hhmm = eccodes.codes_get(handle, "dataDate"), eccodes.codes_get(handle, "dataTime")
            init = pd.Timestamp(f"{date:08d}{hhmm:04d}", tz="UTC")
            start, end = _step_range(eccodes.codes_get(handle, "stepRange"))
            geometry = tuple(
                eccodes.codes_get(handle, key)
                for key in (
                    "gridType",
                    "numberOfDataPoints",
                    "latitudeOfFirstGridPointInDegrees",
                    "longitudeOfFirstGridPointInDegrees",
                    "latitudeOfLastGridPointInDegrees",
                    "longitudeOfLastGridPointInDegrees",
                )
            )
            index = cached_geometry.get(geometry)
            if index is None:
                lats = eccodes.codes_get_array(handle, "latitudes")
                lons = eccodes.codes_get_array(handle, "longitudes")
                di = _increment(eccodes, handle, "iDirectionIncrementInDegrees")
                dj = _increment(eccodes, handle, "jDirectionIncrementInDegrees")
                index = _neighbourhood(lats, lons, latitude, longitude, cells, di, dj)
                cached_geometry[geometry] = index
            values = np.asarray(eccodes.codes_get_values(handle), dtype=float)
            if eccodes.codes_get(handle, "bitmapPresent"):
                values[values == eccodes.codes_get(handle, "missingValue")] = np.nan
            value = float(np.mean(canonical(param, eccodes.codes_get(handle, "units"), values[index])))
            records.setdefault(init, []).append((param, start, end, value))
        finally:
            eccodes.codes_release(handle)
    return {init: pd.DataFrame(rows, columns=TABLE_COLUMNS) for init, rows in records.items()}


def _increment(eccodes, handle, key: str) -> float:
    try:
        value = float(eccodes.codes_get(handle, key))
    except Exception:  # reduced or unstructured grids have no constant increment
        return GRID_STEP_DEG
    return value if value > 0 else GRID_STEP_DEG


def _step_range(text) -> Tuple[int, int]:
    """GRIB stepRange "6" or "0-6" -> (start, end) hours."""
    parts = str(text).split("-")
    return (int(parts[0]), int(parts[-1]))


def split_messages(data: bytes) -> Iterator[bytes]:
    """Split a concatenation of GRIB (edition 1 or 2) messages into single messages."""
    position = 0
    while True:
        start = data.find(b"GRIB", position)
        if start < 0 or start + 16 > len(data):
            return
        edition = data[start + 7]
        if edition == 2:
            length = int.from_bytes(data[start + 8 : start + 16], "big")
        elif edition == 1:
            length = int.from_bytes(data[start + 4 : start + 7], "big")
        else:
            raise ValueError(f"unsupported GRIB edition {edition}")
        yield data[start : start + length]
        position = start + length


# ---------------------------------------------------------------------------
# Evaluating a run
# ---------------------------------------------------------------------------


def _instants(table: pd.DataFrame, param: str) -> pd.Series:
    rows = table[(table["param"] == param) & (table["start"] == table["end"])]
    return rows.groupby("end")["value"].mean().sort_index()


def _interval_amount(table: pd.DataFrame, param: str, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Amount of an accumulated `param` over (start, end] hours: a stored interval if there is one, else the
    difference of two accumulations from the run's start."""
    rows = table[table["param"] == param]
    direct = rows.groupby(["start", "end"])["value"].mean().to_dict()
    total = rows[rows["start"] == 0].groupby("end")["value"].mean().to_dict()
    total.setdefault(0, 0.0)
    out = np.full(len(start), np.nan)
    for i, (a, b) in enumerate(zip(start, end)):
        if (a, b) in direct:
            out[i] = direct[(a, b)]
        elif a in total and b in total:
            out[i] = total[b] - total[a]
    return np.maximum(out, 0.0)  # packing noise can make a dry/dark interval slightly negative


def hourly_values(table: pd.DataFrame, lead_hours: np.ndarray, variables: Sequence[str]) -> Dict[str, np.ndarray]:
    """Variables at `lead_hours` after the run's start, from that run alone.

    Instantaneous fields are interpolated linearly between the run's 6-hourly steps. Accumulated fields are
    split into their 6-hour amounts and given as the mean rate over the hour ending at the valid time, which lies
    in one 6-hour block: precipitation in mm per hour, net solar radiation in W m-2 (like Open-Meteo's hourly
    values, which describe the preceding hour). Wind speed (km/h, Open-Meteo's default) and direction (degrees,
    where the wind comes from) are computed from the interpolated components. NaN where the run doesn't reach.
    """
    lead_hours = np.asarray(lead_hours, dtype=float)
    out: Dict[str, np.ndarray] = {}

    def interp(param: str) -> np.ndarray:
        series = _instants(table, param)
        result = np.full(len(lead_hours), np.nan)
        if series.empty:
            return result
        # A step the run lacks is NaN, like one without a value.
        steps = np.arange(series.index[0], series.index[-1] + 1, STEP_H)
        series = series.reindex(series.index.union(steps))
        x, y = series.index.to_numpy(dtype=float), series.to_numpy(dtype=float)
        inside = (lead_hours >= x[0]) & (lead_hours <= x[-1]) & ~np.isnan(lead_hours)
        result[inside] = np.interp(lead_hours[inside], x, y)
        # A NaN step must not be bridged by its neighbours.
        if np.isnan(y).any():
            bad = np.interp(lead_hours[inside], x, np.isnan(y).astype(float)) > 0
            values = result[inside]
            values[bad] = np.nan
            result[inside] = values
        return result

    def block_rate(param: str, seconds: float) -> np.ndarray:
        valid = ~np.isnan(lead_hours) & (lead_hours > 0)
        end = np.where(valid, np.ceil(np.where(valid, lead_hours, 0) / STEP_H) * STEP_H, -1).astype(int)
        amount = np.full(len(lead_hours), np.nan)
        if valid.any():
            amount[valid] = _interval_amount(table, param, end[valid] - STEP_H, end[valid])
        return amount / seconds

    wind = None
    for variable in variables:
        if variable in ("temperature_2m", "dew_point_2m", "cloud_cover", "pressure_msl"):
            out[variable] = interp(VARIABLE_PARAMS[variable][0])
        elif variable == "precipitation":
            out[variable] = block_rate("tp", STEP_H)
        elif variable == "net_solar_radiation":
            out[variable] = block_rate("ssr", STEP_H * 3600.0)
        elif variable in ("wind_speed_10m", "wind_direction_10m"):
            if wind is None:
                wind = (interp("10u"), interp("10v"))
            out[variable] = _wind(variable, *wind)
        else:
            raise ValueError(f"unknown variable {variable!r}")
    return out


def is_complete(table: pd.DataFrame, archive: str, params: Iterable[str], max_step: int) -> bool:
    """Whether a run's `table` has every value a request for `params` up to `max_step` asks for. Step 0 isn't looked for: no
    row uses it, and an archive may leave out an accumulation that hasn't begun."""
    known = table["value"].notna().to_numpy(dtype=bool)
    have = set(zip(table["param"].to_numpy()[known], table["end"].to_numpy()[known]))
    for param in params:
        spacing = 24 if archive == "s2s" and param not in S2S_6H_PARAMS else STEP_H
        if any((param, end) not in have for end in range(spacing, max_step + 1, spacing)):
            return False
    return True


def daily_values(table: pd.DataFrame, window: np.ndarray, variables: Sequence[str]) -> Dict[str, np.ndarray]:
    """Variables as means over the UTC day `window` (0 = the run's first 24 hours) of an S2S run.

    Temperature, dew point and cloud cover are S2S's own daily means. Wind speed is the mean of the speeds at
    00, 06, 12 and 18 UTC, direction the direction of the mean wind at those times. Precipitation (mm per hour)
    and net solar radiation (W m-2) are the day's amount over 24 hours, the same units as the hourly values.
    """
    window = np.asarray(window)
    valid = (window >= 0) & (window <= S2S_MAX_WINDOW)
    start = np.where(valid, window, 0) * 24
    out: Dict[str, np.ndarray] = {}

    def mean_window(param: str) -> np.ndarray:
        rows = table[(table["param"] == param) & (table["end"] - table["start"] == 24)]
        lookup = rows.groupby("start")["value"].mean()
        return np.where(valid, lookup.reindex(start).to_numpy(dtype=float), np.nan)

    def instants_at(param: str, offset: int) -> np.ndarray:
        series = _instants(table, param)
        return np.where(valid, series.reindex(start + offset).to_numpy(dtype=float), np.nan)

    for variable in variables:
        if variable in ("temperature_2m", "dew_point_2m", "cloud_cover"):
            out[variable] = mean_window(VARIABLE_PARAMS[variable][0])
        elif variable in ("precipitation", "net_solar_radiation"):
            param = VARIABLE_PARAMS[variable][0]
            amount = np.where(valid, _interval_amount(table, param, start, start + 24), np.nan)
            out[variable] = amount / 24.0 if param == "tp" else amount / 86400.0
        elif variable in ("wind_speed_10m", "wind_direction_10m"):
            u = np.stack([instants_at("10u", h) for h in (0, 6, 12, 18)])
            v = np.stack([instants_at("10v", h) for h in (0, 6, 12, 18)])
            if variable == "wind_speed_10m":
                out[variable] = np.mean(np.hypot(u, v), axis=0) * 3.6
            else:
                out[variable] = _wind(variable, np.mean(u, axis=0), np.mean(v, axis=0))
        else:
            raise ValueError(f"{variable!r} has no daily value in S2S")
    return out


def _wind(variable: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    if variable == "wind_speed_10m":
        return np.hypot(u, v) * 3.6
    return np.mod(np.rad2deg(np.arctan2(-u, -v)), 360.0)


def latest_s2s_run(day: pd.Timestamp) -> pd.Timestamp:
    """The latest S2S ECMWF 00 UTC run day on or before the naive date `day`: every day from 2023-06-28, Mondays
    and Thursdays before (checked against the ECDS constraints for 2015-01-01..2026-10-08: no gaps either side)."""
    day = day.normalize()
    if day >= S2S_DAILY_FROM:
        return day
    back = {0: 0, 1: 1, 2: 2, 3: 0, 4: 1, 5: 2, 6: 3}[day.weekday()]
    return day - pd.Timedelta(days=back)


# ---------------------------------------------------------------------------
# The run store
# ---------------------------------------------------------------------------


class RunStore:
    """Decoded runs on disk, as Parquet files per (archive, point, run).

    A published run never changes, so a run is downloaded once and read from here afterwards, whatever range a
    later fetch asks for. Each file name records what was requested, `max_step` and the params, so a field the
    archive doesn't have counts as fetched (it reads as NaN) rather than being asked for again. A run can be spread
    over several files (S2S sends its daily-mean, 6-hourly and 24-hourly fields in separate requests); a read
    combines the files that reach `max_step`. Writes are atomic, and a file another one fully supersedes is
    removed. The ECDS jobs a fetch submitted are kept in `jobs.json`, so a later fetch (or another process)
    collects them instead of submitting them again.
    """

    def __init__(self, root: str):
        self.root = Path(root)

    def _dir(self, archive: str, point: str) -> Path:
        return self.root / f"v{STORE_VERSION}" / archive / point

    @staticmethod
    def _name(init: pd.Timestamp, max_step: int, params: Iterable[str]) -> str:
        return f"{init:%Y%m%d%H}__{max_step}__{'-'.join(sorted(params))}.parquet"

    def _entries(self, archive: str, point: str, init: pd.Timestamp) -> List[Tuple[Path, int, set]]:
        directory = self._dir(archive, point)
        if not directory.is_dir():
            return []
        out = []
        for path in directory.glob(f"{init:%Y%m%d%H}__*.parquet"):
            _, max_step, params = path.stem.split("__")
            out.append((path, int(max_step), set(params.split("-"))))
        return out

    def read(
        self, archive: str, point: str, init: pd.Timestamp, max_step: int, params: Iterable[str]
    ) -> Optional[pd.DataFrame]:
        """The stored fields `params` of this run up to at least `max_step`, or None if they are not all stored."""
        table, stored = self.parts(archive, point, init, max_step, params)
        return table if set(params) <= stored else None

    def parts(
        self, archive: str, point: str, init: pd.Timestamp, max_step: int, params: Iterable[str]
    ) -> Tuple[pd.DataFrame, set]:
        """What is stored of the fields `params` of this run up to at least `max_step`, and which of them that is."""
        needed = set(params)
        usable = [(path, p) for path, step, p in self._entries(archive, point, init) if step >= max_step and p & needed]
        if not usable:
            return pd.DataFrame(columns=TABLE_COLUMNS), set()
        tables = [pd.read_parquet(path) for path, _ in usable]
        table = pd.concat(tables, ignore_index=True) if len(tables) > 1 else tables[0]
        table = table[table["param"].isin(needed)]
        table = table.drop_duplicates(["param", "start", "end"], keep="last").reset_index(drop=True)
        return table, needed & set().union(*(p for _, p in usable))

    def write(
        self, archive: str, point: str, init: pd.Timestamp, max_step: int, params: Iterable[str], table: pd.DataFrame
    ) -> None:
        from ..cache_manager import atomic_write  # noqa: PLC0415 - cache_manager imports this package

        params = set(params)
        directory = self._dir(archive, point)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / self._name(init, max_step, params)
        table = table[table["param"].isin(params)] if len(table) else pd.DataFrame(columns=TABLE_COLUMNS)
        table = table[TABLE_COLUMNS].astype({"param": str, "start": int, "end": int, "value": float})
        table = table.reset_index(drop=True)
        atomic_write(target, lambda tmp: table.to_parquet(tmp, index=False))
        for path, step, stored_params in self._entries(archive, point, init):
            if path != target and stored_params <= params and step <= max_step:
                path.unlink(missing_ok=True)

    # -- ECDS jobs ------------------------------------------------------------

    @property
    def _jobs_path(self) -> Path:
        return self.root / "jobs.json"

    def _jobs_lock(self):
        """The lock on `jobs.json`; a wait for another process that holds it keeps to a refresh's deadline."""
        from ..cache_manager import hold_lock, make_file_lock  # noqa: PLC0415 - cache_manager imports this package

        self.root.mkdir(parents=True, exist_ok=True)
        return hold_lock(make_file_lock(self.root / "jobs.json.lock"), str(self._jobs_path))

    def _read_jobs(self) -> Dict[str, dict]:
        try:
            return json.loads(self._jobs_path.read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def jobs(self) -> Dict[str, dict]:
        with self._jobs_lock():
            return self._read_jobs()

    def update_job(self, job_id: str, entry: Optional[dict]) -> None:
        """Add or replace `job_id`'s entry, or drop it when `entry` is None."""
        from ..cache_manager import atomic_write  # noqa: PLC0415 - cache_manager imports this package

        with self._jobs_lock():
            jobs = self._read_jobs()
            if entry is None:
                jobs.pop(job_id, None)
            else:
                jobs[job_id] = entry
            atomic_write(self._jobs_path, lambda tmp: tmp.write_text(json.dumps(jobs, indent=1, sort_keys=True)))


def point_key(latitude: float, longitude: float, cells: int) -> str:
    return f"{latitude:.4f}_{longitude:.4f}_n{cells}"


# ---------------------------------------------------------------------------
# ECMWF Open Data
# ---------------------------------------------------------------------------


class OpenDataClient:
    """IFS 0.25° `oper` fields from ECMWF Open Data, read field by field with HTTP range requests.

    data.ecmwf.int keeps about the last four days, the AWS mirror (no account needed) everything since early 2023
    (the 0.25° grid from 2024-02-29; net solar radiation and cloud cover from about 2025). Each step file comes with
    an `.index` of JSON lines giving every field's byte range, so only the needed fields are downloaded: about
    0.8 MB per global field. Throttling arrives as HTTP 429/503, or as HTTP 200 with a "Too Many Requests" body
    from data.ecmwf.int, and is retried with backoff on the other mirror (`_http.request`, so a refresh's deadline, timeout
    and retries hold).
    """

    MIRRORS = ("https://data.ecmwf.int/forecasts", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com")
    RECENT_DAYS = 4
    MAX_RETRIES = 7
    BACKOFF_S = 5.0
    BACKOFF_CAP_S = 120.0
    TIMEOUT_S = 120

    def __init__(self, session: requests.Session, logger, now: Callable[[], pd.Timestamp]):
        self.session = session
        self.logger = logger
        self._now = now

    @staticmethod
    def _path(init: pd.Timestamp, step: int) -> str:
        return f"{init:%Y%m%d}/{init:%H}z/ifs/0p25/oper/{init:%Y%m%d%H}0000-{step}h-oper-fc"

    def _mirrors(self, init: pd.Timestamp) -> Tuple[str, ...]:
        recent = init >= self._now() - pd.Timedelta(days=self.RECENT_DAYS)
        return self.MIRRORS if recent else self.MIRRORS[::-1]

    def _get(self, path: str, mirrors: Tuple[str, ...], headers: Optional[dict] = None) -> Optional[bytes]:
        """Body of `path` from the first mirror that has it; None if every mirror answers 404/403."""
        left = list(mirrors)
        while left:
            answer = self._ask(path, left, headers)
            if isinstance(answer, bytes):
                return answer
            left.remove(answer)
        return None

    def _ask(self, path: str, mirrors: List[str], headers: Optional[dict]) -> Union[bytes, str]:
        """Body of `path`, each attempt from the next of `mirrors`, or the mirror that answers that it doesn't have it."""
        turns = _Mirrors(self.session, mirrors)

        def read(response) -> Union[bytes, str, _http.Retry]:
            status, body = response.status_code, response.content
            if status in (403, 404):
                return turns.asked
            throttled = body.lstrip().startswith(b"Too Many Requests")
            if status in (200, 206) and not throttled:
                return body
            wait = _http.retry_after_seconds(response.headers.get("Retry-After"))
            what = "Too Many Requests" if throttled else f"HTTP {status}"
            return _http.Retry(f"{turns.asked}: {what}", wait=wait, status=429 if throttled else status)

        def give_up(retry: _http.Retry, attempts: int) -> BaseException:
            return RuntimeError(
                f"ECMWF Open Data: could not download {path} after {attempts} attempts; last error: {retry.error}"
            )

        def log(attempt: int, retries: int, retry: _http.Retry, wait: Optional[float]) -> None:
            if wait is not None:
                self.logger.warning(
                    f"ECMWF Open Data: {path}: {retry.error}; attempt {attempt + 1} of {retries + 1}, "
                    f"trying again in {wait:.0f} s"
                )

        return _http.request(
            turns,
            path,
            headers=headers,
            timeout=self.TIMEOUT_S,
            retries=self.MAX_RETRIES,
            backoff=self.BACKOFF_S,
            max_wait=self.BACKOFF_CAP_S,
            read=read,
            give_up=give_up,
            log=log,
            label=f"ECMWF Open Data {path}",
        )

    def fetch_run(
        self, init: pd.Timestamp, params: Sequence[str], steps: Sequence[int]
    ) -> Optional[Tuple[List[bytes], bool]]:
        """The GRIB messages of `params` at `steps` of the run initialised at `init`, and whether every step was
        there; None if the run isn't on any mirror. A field missing from an existing step (e.g. cloud cover before
        2025) is just left out, but a missing step file means the run may still be being published."""
        mirrors = self._mirrors(init)
        messages: List[bytes] = []
        found_any = False
        complete = True
        for step in steps:
            index = self._get(self._path(init, step) + ".index", mirrors)
            if index is None:
                if not found_any:
                    return None  # no first step: the run isn't there (or not published yet)
                complete = False
                continue
            found_any = True
            entries = []
            for line in index.decode("utf-8", "replace").splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                entry = json.loads(line)
                if entry.get("param") in params and entry.get("levtype") == "sfc" and entry.get("type", "fc") == "fc":
                    entries.append((int(entry["_offset"]), int(entry["_length"])))
            for first, last, parts in _merge_ranges(sorted(entries)):
                body = self._get(self._path(init, step) + ".grib2", mirrors, {"Range": f"bytes={first}-{last}"})
                if body is None:
                    complete = False
                    continue
                messages.extend(split_messages(body))
        return messages, complete


class _Mirrors:
    """What `_http.request` calls `get` on: attempt n asks the n-th mirror, round and round (`asked`, the last one)."""

    def __init__(self, session: requests.Session, mirrors: List[str]):
        self._session = session
        self._mirrors = itertools.cycle(tuple(mirrors))
        self.asked = ""

    def get(self, path: str, **kwargs):
        self.asked = next(self._mirrors)
        return self._session.get(f"{self.asked}/{path}", **kwargs)


def _merge_ranges(entries: List[Tuple[int, int]]) -> List[Tuple[int, int, int]]:
    """Adjacent (offset, length) byte ranges merged into (first byte, last byte, count) for fewer requests."""
    merged: List[List[int]] = []
    for offset, length in entries:
        if merged and offset == merged[-1][1] + 1:
            merged[-1][1] = offset + length - 1
            merged[-1][2] += 1
        else:
            merged.append([offset, offset + length - 1, 1])
    return [tuple(m) for m in merged]


# ---------------------------------------------------------------------------
# ECDS (TIGGE and S2S)
# ---------------------------------------------------------------------------


class EcdsSession(requests.Session):
    """The session `ecmwf-datastores-client` sends every request with: each goes through `_http.request`, so the retries, the
    waits and a refresh's deadline, timeout and retries are the package's. The client itself is told not to retry
    (`maximum_tries=1`): its own loop asks a failing service 500 times, 120 s apart, on no clock but its own."""

    TIMEOUT_S = 60
    MAX_RETRIES = 4
    BACKOFF_S = 5.0
    MAX_WAIT_S = 120.0

    def request(self, method, url, params=None, headers=None, timeout=None, **kwargs):  # noqa: D102
        send = super().request

        class Attempt:
            @staticmethod
            def get(address: str, **sent):
                return send(method, address, **sent, **kwargs)

        def read(response):
            status = response.status_code
            if status != 429 and status < 500:
                return response  # the client raises for a 4xx with the server's message
            error = requests.HTTPError(f"ECDS: HTTP {status} for {method.upper()} {url}", response=response)
            wait = _http.retry_after_seconds(response.headers.get("Retry-After"))
            return _http.Retry(f"HTTP {status}", wait=wait, exception=error)

        return _http.request(
            Attempt,
            url,
            params=params,
            headers=headers,
            timeout=self.TIMEOUT_S if timeout is None else timeout,
            retries=self.MAX_RETRIES,
            backoff=self.BACKOFF_S,
            max_wait=self.MAX_WAIT_S,
            read=read,
            give_up=lambda retry, attempts: retry.exception,
            label=f"ECDS {method.upper()} {url}",
        )


class EcdsJobs:
    """Submit, poll and download ECDS jobs through `ecmwf-datastores-client`. Kept tiny so tests can replace it."""

    URL = "https://ecds.ecmwf.int/api"

    def __init__(self, api_key: Optional[str]):
        try:
            from ecmwf.datastores import Client  # noqa: PLC0415
        except ImportError as error:
            raise ImportError(
                "EcmwfForecastSource needs ecmwf-datastores-client for TIGGE and S2S: pip install 'epftoolbox2[ecmwf]'"
            ) from error
        self._session = EcdsSession()
        self._client = Client(
            url=self.URL,
            key=api_key,
            progress=False,
            maximum_tries=1,
            timeout=EcdsSession.TIMEOUT_S,
            session=self._session,
        )

    def submit(self, collection: str, request: dict) -> str:
        return self._client.submit(collection, request).request_id

    def state(self, job_id: str) -> Tuple[str, str]:
        """("pending" | "successful" | "failed" | "gone", message). "gone": ECDS no longer knows the job (its
        results expired or it was deleted), so its runs have to be requested again."""
        try:
            remote = self._client.get_remote(job_id)  # asks for the job, so a forgotten one is a 404 here already
            status = remote.status
        except requests.HTTPError as error:
            if _http_status(error) == 404:
                return "gone", str(error)
            raise
        if status in ("accepted", "running"):
            return "pending", ""
        if status == "successful":
            return "successful", ""
        if status in ("dismissed", "deleted"):
            return "gone", f"ECDS job state {status!r}"
        try:
            remote.results_ready
        except (requests.RequestException, _http.SourceTimeout):  # the question failed, not the job
            raise
        except Exception as error:  # ProcessingFailedError carries the server's message
            return "failed", str(error)
        return "failed", f"ECDS job state {status!r}"

    def download(self, job_id: str, target: str) -> bool:
        """Download the job's results to `target`; False if they are gone (expired) and the job must be redone."""
        try:
            # Not the client's own `download`: it retries and waits by itself, whatever the session.
            results = self._client.get_remote(job_id).get_results()
            response = self._session.get(results.location)
            response.raise_for_status()
        except requests.HTTPError as error:
            if _http_status(error) in (404, 410):
                return False
            raise
        Path(target).write_bytes(response.content)
        return True


def _http_status(error: requests.HTTPError) -> Optional[int]:
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None)


def is_permanent_failure(message: str, young: bool = False) -> bool:
    """An ECDS failure that will not go away by asking again: the archive lost the data, or has none. It says the latter of a
    run that is only late as well, so that is no verdict while a run asked for is `young`."""
    text = message.lower()
    if any(marker in text for marker in ("damaged tape", "data unavailab")):
        return True
    return not young and any(
        marker in text for marker in ("no data", "data is not available", "data are not available")
    )
