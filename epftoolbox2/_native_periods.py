"""The period each value of a column really covers, where it is longer than one slot of the frame that holds it.

`ResampleTransformer(freq="15min")` spreads an hourly value over four quarter-hours. The 10:15 slot then holds the value of
10:00-11:00, which a `realised` rule calls known an hour after 11:00, not after 10:30, and nothing in the numbers says so. So the
transformer records, per column, the periods its values came from (`NativePeriods`), and the record travels with the frame, in
`df.attrs[NATIVE_PERIODS_ATTR]`: `InformationSet.for_frame(df)` reads it for the very frame a model is given, through
whatever transformers ran after, a `to_parquet` round trip included.

The record is JSON text: pandas deep-copies `attrs` on every operation and writes them into Parquet as JSON, and it keeps them
in a `concat` only where they compare equal.
"""

import functools
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ._attrs import ATTRS_PREFIX
from ._date_utils import zone_name

NATIVE_PERIODS_ATTR = ATTRS_PREFIX + "native_periods"

_MINUTE_NS = 60 * 1_000_000_000
_DAY_MINUTES = 1440.0
# A period from this length on is counted in calendar days of its zone (a 23-hour day is one), as ResampleTransformer reads it.
CALENDAR_DAY_NS = 23 * 60 * _MINUTE_NS


@dataclass(frozen=True)
class NativePeriods:
    """The periods a column's values came from, as runs in time.

    A run is `(start, length, phase, days)`, in minutes since 1970-01-01: from the instant `start` on, up to the next run, the values
    cover periods of `length` minutes that start at `phase` and every `length` minutes from there; 0 is no spread value, each
    slot being its own period. With `days` the periods are whole calendar days: `length` and `phase` are on the wall clock of `zone`.
    The first run also holds before its start (None) and the last one after its end, and a run holds through a gap, so a slot with
    no value yet (a live frame ends at the last one published) is read as the values around it are.

    `zone` is that of the index the values were resampled on (its instants are UTC minutes), or None for a naive index, whose
    minutes are its own wall clock's.
    """

    zone: Optional[str]
    runs: Tuple[Tuple[Optional[float], float, float, bool], ...]

    @classmethod
    def from_observations(
        cls, times: np.ndarray, ends: np.ndarray, spread: np.ndarray, tz: Any
    ) -> Optional["NativePeriods"]:
        """The record of a column whose values start at `times` and end at `ends` (int64 ns, sorted), `spread` marking those that
        reach over more than one slot of the output; None if none does."""
        if not spread.any():
            return None
        zone = zone_name(tz)
        lengths = ends - times
        # A calendar day needs a zone that reads back to be counted in; without one each day is a period of its own length.
        days = (lengths >= CALENDAR_DAY_NS) & (tz is None or zone is not None)
        lengths = np.where(days, np.rint(lengths / (_DAY_MINUTES * _MINUTE_NS)) * _DAY_MINUTES * _MINUTE_NS, lengths)
        lengths = lengths.astype(np.int64)
        clock = times if not days.any() else np.where(days, _wall_ns(times, zone), times)
        phase = np.mod(clock, lengths)
        changes = np.ones(len(times), dtype=bool)
        changes[1:] = (lengths[1:] != lengths[:-1]) | (phase[1:] != phase[:-1]) | (days[1:] != days[:-1])
        runs = []
        for part in np.split(np.arange(len(times)), np.flatnonzero(changes)[1:]):
            one = part[0]
            run = (float(lengths[one]) / _MINUTE_NS, float(phase[one]) / _MINUTE_NS, bool(days[one]))
            if not spread[part].any():
                run = (0.0, 0.0, False)
            if not runs or runs[-1][1:] != run:
                runs.append((float(times[one]) / _MINUTE_NS if runs else None, *run))
        return cls("UTC" if tz is not None and zone is None else zone, tuple(runs))

    def __repr__(self) -> str:
        """Tells two records apart: the information set keeps verdicts by the `repr` of the column they are for."""
        if len(self.runs) <= 4:
            return f"NativePeriods(zone={self.zone!r}, runs={self.runs!r})"
        digest = hashlib.sha256(json.dumps(self.to_json()).encode()).hexdigest()
        return f"NativePeriods(zone={self.zone!r}, {len(self.runs)} runs, sha256={digest})"

    @property
    def naive(self) -> bool:
        return self.zone is None

    @property
    def lengths(self) -> Tuple[float, ...]:
        """The lengths in minutes of the periods that were spread, shortest first (a calendar day is 1440)."""
        return tuple(sorted({length for _, length, _, _ in self.runs if length}))

    def longer_than(self, step: float, through: Optional[str] = None) -> Tuple[float, ...]:
        """`lengths` over `step` minutes, of the runs that begin by the end of the day `through` (every run without it)."""
        edge = np.inf
        if through is not None:
            midnight = pd.Timestamp(through) + pd.Timedelta(days=1)
            edge = float(_instant_minutes(np.array([midnight.value / _MINUTE_NS]), self.zone)[0])
        held = {length for start, length, *_ in self.runs if start is None or start < edge}
        return tuple(sorted(length for length in held if length > step))

    def end_of(self, minutes: np.ndarray) -> np.ndarray:
        """For slots that end at these minutes (the record's own: UTC, or a naive index's wall clock), the end of the period of the
        value each holds: the slot's own end, or later."""
        minutes = np.asarray(minutes, dtype=float)
        out = minutes.copy()
        starts = np.array([-np.inf if start is None else start for start, *_ in self.runs])
        run_of = np.searchsorted(starts, minutes, side="left") - 1  # the run that holds the moment before the slot ends
        for number, (_, length, phase, days) in enumerate(self.runs):
            held = (run_of == number) & np.isfinite(minutes)
            if not length or not held.any():
                continue
            at = minutes[held]
            clock = _wall_minutes(at, self.zone) if days else at
            end = phase + np.ceil((clock - phase) / length) * length
            out[held] = np.maximum(at, _instant_minutes(end, self.zone) if days else end)
        return out

    def start_of(self, minutes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """For slots that end at these minutes (as in `end_of`), the start and the length of the period of the value each holds;
        NaN where nothing was spread, and for whole calendar days."""
        minutes = np.asarray(minutes, dtype=float)
        begin, size = np.full(minutes.shape, np.nan), np.full(minutes.shape, np.nan)
        starts = np.array([-np.inf if start is None else start for start, *_ in self.runs])
        run_of = np.searchsorted(starts, minutes, side="left") - 1
        for number, (_, length, phase, days) in enumerate(self.runs):
            if length and not days:
                held = (run_of == number) & np.isfinite(minutes)
                begin[held] = phase + (np.ceil((minutes[held] - phase) / length) - 1.0) * length
                size[held] = length
        return begin, size

    def to_json(self) -> list:
        return [self.zone, [list(run) for run in self.runs]]

    @classmethod
    def from_json(cls, value: Sequence[Any]) -> "NativePeriods":
        zone, runs = value
        return cls(
            zone,
            tuple(
                (None if start is None else float(start), float(length), float(phase), bool(days))
                for start, length, phase, days in runs
            ),
        )


Records = Mapping[str, Tuple[NativePeriods, ...]]


def native_periods_of(df: pd.DataFrame) -> Records:
    """Column -> its records, as the transformers that built `df` left them; an empty tuple for a column resampled without a value
    spread. A column that isn't there wasn't resampled, as far as the frame can tell."""
    text = getattr(df, "attrs", {}).get(NATIVE_PERIODS_ATTR)
    return _parse(text) if isinstance(text, str) else {}


def set_native_periods(df: pd.DataFrame, records: Records) -> None:
    """Write the records into `df.attrs`, over the ones there."""
    held = {name: [record.to_json() for record in found] for name, found in records.items() if isinstance(name, str)}
    df.attrs[NATIVE_PERIODS_ATTR] = json.dumps(held, sort_keys=True)


def with_new_periods(
    before: Records, found: Mapping[Any, Optional[NativePeriods]]
) -> Dict[str, Tuple[NativePeriods, ...]]:
    """The records of a frame resampled again: a value spread twice covers the longest of its periods, so both records stay."""
    out = {}
    for name, record in found.items():
        held = tuple(before.get(name, ()))
        out[name] = held if record is None or record in held else (*held, record)
    return out


def read_naive_as_utc(df: pd.DataFrame) -> None:
    """Say that the naive minutes of `df`'s records are UTC, as `TimezoneTransformer` reads a naive index."""
    records = native_periods_of(df)
    if any(record.naive for found in records.values() for record in found):
        set_native_periods(
            df,
            {
                name: tuple(NativePeriods("UTC", one.runs) if one.naive else one for one in found)
                for name, found in records.items()
            },
        )


@functools.lru_cache(maxsize=64)
def _parse(text: str) -> Records:
    return {name: tuple(NativePeriods.from_json(one) for one in found) for name, found in json.loads(text).items()}


def _wall_ns(ns: np.ndarray, zone: Optional[str]) -> np.ndarray:
    if zone is None or zone == "UTC":
        return ns
    return pd.DatetimeIndex(ns, tz="UTC").tz_convert(zone).tz_localize(None).as_unit("ns").asi8


def _wall_minutes(minutes: np.ndarray, zone: Optional[str]) -> np.ndarray:
    if zone is None or zone == "UTC":
        return minutes
    return _wall_ns(np.round(minutes * _MINUTE_NS).astype(np.int64), zone) / _MINUTE_NS


def _instant_minutes(wall: np.ndarray, zone: Optional[str]) -> np.ndarray:
    """The later of the two instants of a repeated wall time, and the switch for one the clocks skip: never early."""
    if zone is None or zone == "UTC":
        return wall
    index = pd.DatetimeIndex(np.round(wall * _MINUTE_NS).astype(np.int64))
    known = index.tz_localize(zone, ambiguous=np.zeros(len(index), dtype=bool), nonexistent="shift_forward")
    return known.as_unit("ns").asi8 / _MINUTE_NS
