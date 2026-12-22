"""When each fuel column is known: an oracle over every series of the catalogue, both clock changes, several zones and issue
times, written from the release models' description alone (`datetime` and `zoneinfo`, none of the source's own code).

Every observation holds its period's ordinal, so a value says which observation it is and when that one came out."""

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel.spec import Provider
from epftoolbox2.data.sources.fuel import FuelSource
from epftoolbox2.information_set import InformationSet, InformationSetError

UTC = dt.timezone.utc
ZONES = ["Europe/Brussels", "Europe/London", "Europe/Helsinki", "UTC"]
SWITCHES = {"spring": ("2024-03-27", "2024-04-16"), "autumn": ("2024-10-23", "2024-11-12")}
ISSUES = ["00:00", "02:30", "05:59", "06:00", "11:45", "23:30"]


def instants(day: dt.date, text: str, zone: str):
    """The instants a wall-clock time of `zone` can mean on a date: two where the clock repeats it; where it skips it, the
    times an hour apart that either offset gives."""
    wall = dt.datetime.combine(day, dt.time.fromisoformat(text), ZoneInfo(zone))
    return [wall.replace(fold=fold).astimezone(UTC) for fold in (0, 1)]


def released(series, period: dt.date) -> dt.datetime:
    """The latest instant the series' release model can mean for this period."""
    release = series.release
    if release.kind == "after_day":
        day = period + dt.timedelta(days=release.days_after)
    else:
        month = period.month - 1 + release.months_after
        day = dt.date(period.year + month // 12, month % 12 + 1, release.day_of_month)
    return max(instants(day, release.time, release.zone))


class Ordinals(Provider):
    """Every day (or month) has an observation, up to long after the days read: what came out too late must be left out."""

    attribution = ""

    def __init__(self, name):
        self.name = name

    def fetch(self, http, series, since, until):
        out = {}
        for one in series:
            freq = "D" if one.period == "day" else "MS"
            periods = pd.date_range(since.normalize().replace(day=1), until + pd.Timedelta(days=90), freq=freq)
            out[one.id] = pd.Series([float(p.toordinal()) for p in periods], index=periods)
        return out


@pytest.fixture
def ordinals(monkeypatch):
    for name in list(_fuel.PROVIDERS):
        monkeypatch.setitem(_fuel.PROVIDERS, name, Ordinals(name))


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("zone", ZONES)
def test_every_series_holds_the_newest_value_out_by_the_issue_time_on_the_rows_day(ordinals, zone, switch):
    ids = sorted(_fuel.CATALOGUE)
    start, end = (pd.Timestamp(text, tz=zone).tz_convert("UTC") for text in SWITCHES[switch])
    for issue_time in ISSUES:
        frame = FuelSource(ids, issue_time=issue_time, timezone=zone, age=False).fetch(start, end).tz_convert(zone)
        days = np.array([stamp.date() for stamp in frame.index])
        for one in ids:
            series, column = _fuel.CATALOGUE[one], frame[f"fuel_{one}"]
            for day in np.unique(days):
                values = column[days == day].unique()
                assert len(values) == 1, (one, day)  # one value on every row of the local day
                issue = min(instants(day, issue_time, zone))  # a repeated issue time at its first occurrence
                used = dt.date.fromordinal(int(values[0]))
                assert released(series, used) <= issue, (one, zone, issue_time, day, used)
                following = used + dt.timedelta(days=1 if series.period == "day" else 32)
                following = following if series.period == "day" else following.replace(day=1)
                # Nothing newer was out by the latest instant the issue time can mean, but within the hour of a clock change.
                hour = dt.timedelta(hours=1)
                assert released(series, following) > issue - hour, (one, zone, issue_time, day, used)


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("source_zone", ZONES)
@pytest.mark.parametrize("frame_zone", [*ZONES, "Europe/Warsaw"])
def test_the_check_never_passes_a_value_that_came_out_after_the_model_s_issue(
    ordinals, frame_zone, source_zone, switch
):
    """Whatever the zones of the source, the frame and the model's issue time: each predictor the check passes holds, on every
    issue day, an observation released by the model's issue instant. A frame on another clock than the source's is refused."""
    ids = ["the_gas", "eua_auction", "brent_front", "ecb_usd"]
    first, last = (pd.Timestamp(text) for text in SWITCHES[switch])
    span = [t.tz_localize("UTC") for t in (first - pd.Timedelta(days=5), last + pd.Timedelta(days=5))]
    names = [f"fuel_{one}{shift}" for one in ids for shift in ("", "_d-1", "_d+1")]
    passed = refused = 0
    for source_issue in ("02:30", "11:45"):
        source = FuelSource(ids, issue_time=source_issue, timezone=source_zone, age=False)
        frame = source.fetch(*span).tz_convert(frame_zone)
        same_clock = (frame.index.tz_convert(source_zone).tz_localize(None) == frame.index.tz_localize(None)).all()
        by_cell = {stamp: row for stamp, row in zip(frame.index, frame.to_numpy())}
        for model_issue, issue_zone in (("02:30", "Europe/Brussels"), ("11:45", "Europe/Helsinki"), ("12:45", "UTC")):
            info = InformationSet(model_issue, issue_zone).with_source_rules([source])
            expanded = {(period, 1): names for period in range(24)}
            check = (expanded, "price", "1h", frame.index, str(first.date()), str(last.date()))
            if not same_clock:
                with pytest.raises(InformationSetError, match="as known at the source's issue time on D"):
                    info.violations(*check, check_target=False)
                refused += 1
                continue
            late = {(one.predictor, one.period) for one in info.violations(*check, check_target=False)[0]}
            for day in pd.date_range(first, last):
                issue = max(instants(day.date(), model_issue, issue_zone))
                for i, one in enumerate(ids):
                    for shift, offset in (("", 0), ("_d-1", -1), ("_d+1", 1)):
                        for period in range(24):
                            if (f"fuel_{one}{shift}", period) in late:
                                continue
                            wall = day + pd.Timedelta(days=offset, hours=period)
                            for ambiguous in (True, False):
                                stamp = wall.tz_localize(frame_zone, ambiguous=ambiguous, nonexistent="NaT")
                                if stamp is pd.NaT:
                                    continue
                                used = dt.date.fromordinal(int(by_cell[stamp][i]))
                                assert released(_fuel.CATALOGUE[one], used) <= issue, (one, shift, day, period, used)
                                passed += 1
    assert passed or refused
