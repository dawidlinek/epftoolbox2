"""The week-ahead load forecast (ENTSO-E A65/A31) follows each market's own Monday-to-Sunday week, never earlier than Brussels'.

A31 holds one value per local date of the market, and the whole of next week is published on Friday at 10:00 Brussels, two hours
before the 12:00 CET day-ahead gate closure, in every zone. The built-in rule can't tell whose week a column holds, and the data's
dates are the market's only on a frame in its zone, so it reads the later of the data's week and Brussels'
(`Availability.weekly(..., week_zone="later_of_data_and_rule")`), and the publication instant in Brussels. It used to read the week
in Brussels dates alone: on an hourly frame of a zone ahead of Brussels the first hour of a Monday is Sunday there, so it was taken as
published a week early (Helsinki: 12 keys of two January weeks forecast before the value existed); that is gone. Then it read the
data's week alone (`week_zone="data"`), which on a market's frame converted to UTC and issued in UTC read Warsaw's Monday 00:00
(23:00Z on Sunday) in the week before, published a week early; the floor of Brussels' week removes that. In a zone behind Brussels
the last hour of a Sunday is Monday there, so the built-in rule takes it as published a week late (Lisbon, Dublin: 14 keys called
unpublished), as the Brussels week always did; an `EntsoeSource`'s rule, or a rule of yours with `week_zone="data"`, reads the
market's own week there. A user's weekly rule keeps its meaning: its week is its own zone's unless it says `week_zone`.

The truth here is written down from that description alone (`published` and `delivery_date` below) and compared with every cell the
check reads, on daily, hourly and 15-minute frames over January and both switch weekends, in EU zones (which switch together) and in
zones that switch on other dates or never.
"""

import datetime
import json
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources.entsoe import EntsoeSource
from epftoolbox2.information_set import (
    _STEP_MINUTES,
    LATER_OF_DATA_AND_RULE,
    Availability,
    InformationSet,
    InformationSetError,
    default_rules,
)
from epftoolbox2.models import NaiveModel
from epftoolbox2.models._calendar import periods_per_day
from epftoolbox2.models._worker import _worker_init
from epftoolbox2.pipelines import DataPipeline, ModelPipeline

COLUMN = "load_forecast_daily_max"
TSO = f"{COLUMN}_d+{{horizon}}"
HORIZON = 9
BRUSSELS = "Europe/Brussels"
# The rule before the Brussels floor: the data's week alone. A rule of yours with `week_zone="data"` is it, to the bit.
DATA_WEEK = Availability.weekly("friday", "10:00", vintage="latest_revision", week_zone="data")
# The rule before that: the week of Brussels' dates.
BRUSSELS_WEEK = Availability.weekly("friday", "10:00", vintage="latest_revision")
# Issue days of each window; the frame reaches 12 days past the last, so every target has a row.
WINDOWS = {
    "january": ("2024-01-08", "2024-01-28"),
    "spring": ("2024-03-01", "2024-04-02"),  # New York switches on 10 March, the EU on 31 March
    "autumn": ("2024-10-18", "2024-11-05"),  # the EU on 27 October, New York on 3 November
}


def published(day: datetime.date) -> pd.Timestamp:
    """When A31's value of the local date `day` is out: Friday 10:00 Brussels before the Monday of its week."""
    monday = day - datetime.timedelta(days=day.weekday())
    return pd.Timestamp(f"{monday - datetime.timedelta(days=3)} 10:00", tz="Europe/Brussels")


def issued(day: datetime.date, time: str, zone: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {time}", tz=zone)


def frame_index(zone: str, freq: str, window: str) -> pd.DatetimeIndex:
    """Rows from 2 days before the window's first issue day to 12 after its last, at noon for a daily frame."""
    first = pd.Timestamp(WINDOWS[window][0]) - pd.Timedelta(days=2)
    last = pd.Timestamp(WINDOWS[window][1]) + pd.Timedelta(days=12)
    if freq == "1D":
        return (pd.date_range(first, last, freq="D") + pd.Timedelta(hours=12)).tz_localize(zone)
    return pd.date_range(first.tz_localize(zone), last.tz_localize(zone), freq=freq, inclusive="left")


def known_cells(info: InformationSet, column: str, zone: str, freq: str, window: str, horizon: int) -> tuple:
    """Whether the check calls `column_d+{horizon}` known, as [period, issue day], and which cells the data's clock skips."""
    index = frame_index(zone, freq, window)
    days = pd.date_range(*WINDOWS[window], freq="D")
    clock = info._issue_clock(days, index, freq)
    step = _STEP_MINUTES[freq]
    periods = np.arange(periods_per_day(freq))
    avail = clock.available(info._resolve_for(f"{column}_d+{horizon}", step), periods, step)
    return avail <= clock.issue[None, :], clock.skipped(periods, step), [day.date() for day in days]


def by_hand(days, n_periods: int, horizon: int, issue: str, issue_zone: str, out=published) -> np.ndarray:
    """The truth as [period, issue day]: the value of the local date D + horizon is out by the issue on D. A `_d+k` shift keeps
    the wall clock, so every period of the row reads the same local date."""
    row = [out(day + datetime.timedelta(days=horizon)) <= issued(day, issue, issue_zone) for day in days]
    return np.tile(np.array(row), (n_periods, 1))


def delivery_date(instant: pd.Timestamp, market: str, floor: str = None) -> datetime.date:
    """The date whose week a slot at `instant` is read in: the market's, or with `floor` the later of the market's and that zone's
    (what the built-in rule reads, "Europe/Brussels")."""
    date = instant.tz_convert(market).date()
    return date if floor is None else max(date, instant.tz_convert(floor).date())


def by_hand_cells(
    zone: str, freq: str, days, horizon: int, issue: str, issue_zone: str, market: str = None, floor: str = BRUSSELS
) -> np.ndarray:
    """The truth as [period, issue day] for `COLUMN_d+{horizon}` on a frame of `zone`'s clock holding `market`'s dates (the frame's
    own by default): each slot's instant (a daily row's at its date's last slot), its delivery date (`delivery_date`, the later of
    the market's and `floor`'s), and that date's publication against the issue."""
    step = _STEP_MINUTES[freq]
    out = np.zeros((periods_per_day(freq), len(days)), dtype=bool)
    for d, day in enumerate(days):
        for p in range(out.shape[0]):
            wall = pd.Timestamp(day + datetime.timedelta(days=horizon))
            wall += pd.Timedelta(hours=23) if freq == "1D" else pd.Timedelta(minutes=p * step)
            instant = wall.tz_localize(zone, ambiguous=False, nonexistent="shift_forward")
            out[p, d] = published(delivery_date(instant, market or zone, floor)) <= issued(day, issue, issue_zone)
    return out


# EU zones east of, at and west of Brussels, New York (other switch dates) and Kolkata (no DST, 4.5 hours ahead, issued at 12:00
# there, before Friday's 10:00 Brussels).
ZONES = ["Europe/Helsinki", "Europe/Warsaw", "Europe/Lisbon", "Europe/Dublin", "America/New_York", "Asia/Kolkata"]
FREQS = ["1D", "1h", "15min"]
# Every pair of levels of zone, frequency and window, in 18 of the 54 cells: the window is (zone + frequency) mod 3.
GRID = [(zone, freq, list(WINDOWS)[(z + f) % 3]) for z, zone in enumerate(ZONES) for f, freq in enumerate(FREQS)]


@pytest.mark.parametrize(("zone", "freq", "window"), GRID)
def test_the_built_in_rule_reads_the_market_s_own_week_never_before_the_brussels_week(zone, freq, window):
    """On a frame in its market's zone: Helsinki's, Warsaw's and Kolkata's own week, and west of Brussels (Lisbon, Dublin, New
    York) the Brussels week in the hours that are already Monday there, which only a rule naming the market's week reads exactly."""
    info = InformationSet("12:00", zone)
    for horizon in range(1, HORIZON + 1):
        known, skipped, days = known_cells(info, COLUMN, zone, freq, window, horizon)
        expected = by_hand_cells(zone, freq, days, horizon, "12:00", zone)
        wrong = np.argwhere((known != expected) & ~skipped)
        assert not len(wrong), [(days[d], int(p), horizon, bool(known[p, d])) for p, d in wrong[:5]]


@pytest.mark.parametrize(("zone", "freq", "window"), GRID)
def test_a_rule_of_the_data_s_week_publishes_each_market_s_own_week(zone, freq, window):
    """`week_zone="data"`, the rule before the floor and a rule of yours: each market's own week on a frame in its zone, west of
    Brussels too."""
    info = InformationSet("12:00", zone, rules={COLUMN: DATA_WEEK})
    for horizon in range(1, HORIZON + 1):
        known, skipped, days = known_cells(info, COLUMN, zone, freq, window, horizon)
        expected = by_hand(days, known.shape[0], horizon, "12:00", zone)
        wrong = np.argwhere((known != expected) & ~skipped)
        assert not len(wrong), [(days[d], int(p), horizon, bool(known[p, d])) for p, d in wrong[:5]]


@pytest.mark.parametrize("window", list(WINDOWS))
@pytest.mark.parametrize("freq", ["1D", "1h", "15min"])
def test_in_warsaw_the_rule_is_bitwise_the_brussels_week_it_was(freq, window):
    """Warsaw's dates are Brussels' at every instant, so reading the week in the data's dates changes no instant there."""
    before = InformationSet("12:00", "Europe/Warsaw", rules={COLUMN: Availability.weekly("friday", "10:00")})
    after = InformationSet("12:00", "Europe/Warsaw")
    index = frame_index("Europe/Warsaw", freq, window)
    days = pd.date_range(*WINDOWS[window], freq="D")
    step = _STEP_MINUTES[freq]
    periods = np.arange(periods_per_day(freq))
    for horizon in (0, 1, 3, 7, 9):
        name = f"{COLUMN}_d+{horizon}" if horizon else COLUMN
        found = [
            info._issue_clock(days, index, freq).available(info._resolve_for(name, step), periods, step)
            for info in (before, after)
        ]
        assert np.array_equal(found[0], found[1]), name


# ---------------------------------------------------------------------------
# Forecasts: NaiveModel(known_only=True) and the check at "raise"
# ---------------------------------------------------------------------------


class InProcessPool:
    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
        _worker_init(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def submit(self, task, *args):
        future = Future()
        try:
            future.set_result(task(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass


@pytest.fixture
def single_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")
    monkeypatch.setattr("epftoolbox2.models.base.ProcessPoolExecutor", InProcessPool)


def tso_frame(zone: str, freq: str, first: str = "2024-01-13", days: int = 30) -> pd.DataFrame:
    """Each `_d+k` column holds the ordinal of the local date it is the value of, so a forecast says which date it read."""
    if freq == "1D":
        index = (pd.date_range(first, periods=days, freq="D") + pd.Timedelta(hours=12)).tz_localize(zone)
    else:
        start = pd.Timestamp(first).tz_localize(zone)
        index = pd.date_range(start, start + pd.Timedelta(days=days), freq=freq, inclusive="left")
    ordinal = np.array([day.toordinal() for day in index.tz_localize(None).date])
    frame = pd.DataFrame({"y": np.arange(len(index), dtype=float)}, index=index)
    for k in range(HORIZON + 1):
        frame[f"{COLUMN}_d+{k}"] = (ordinal + k).astype(float)
    return frame


def tso_keys(zone: str, freq: str, issue_days=None, horizons=None, info=None, save_dir=None) -> set:
    frame = tso_frame(zone, freq)
    report = (
        ModelPipeline(information_set=info or InformationSet("12:00", zone), availability="raise")
        .add_model(NaiveModel([TSO], name="TSO"))
        .run(
            frame,
            target="y",
            freq=freq,
            test=("2024-01-15", "2024-01-28"),
            issue_days=issue_days,
            save_dir=save_dir,
            **({"horizons": horizons} if horizons else {"horizon": HORIZON}),
        )
    )
    records = list(report.refs["TSO"].iter_records())
    for record in records:  # the value of the target's own local date
        assert record["prediction"] == datetime.date.fromisoformat(record["target_date"]).toordinal()
    return {(record["run_date"], record["hour"], record["horizon"]) for record in records}


def keys_by_hand(zone: str, freq: str, floor: str = BRUSSELS) -> set:
    """The keys whose value is out at the issue: by the built-in rule's week (the later of the market's and `floor`'s), or with
    `floor=None` the market's own."""
    days = pd.date_range("2024-01-15", "2024-01-28").date
    out = set()
    for horizon in range(1, HORIZON + 1):
        known = by_hand_cells(zone, freq, days, horizon, "12:00", zone, floor=floor)
        out |= {(days[d].isoformat(), int(p), horizon) for p, d in np.argwhere(known)}
    return out


@pytest.mark.parametrize(
    ("zone", "freq", "brussels"),
    [
        # The Brussels week's look-ahead, gone: 12 keys of period 0 forecast before the value existed
        ("Europe/Helsinki", "1h", 0),
        ("Europe/Helsinki", "1D", 0),
        # The Brussels week of the last period: 14 keys called unpublished, as the Brussels week always did
        ("Europe/Lisbon", "1h", 14),
        ("Europe/Lisbon", "1D", 14),
        ("Europe/Dublin", "1D", 14),
        ("Europe/Warsaw", "1h", 0),
    ],
)
def test_a_naive_forecast_of_the_tso_exists_exactly_where_its_value_was_out(zone, freq, brussels, single_process):
    """By the built-in rule a key exists where its week, never earlier than Brussels', is out; by a rule of the data's week
    (`week_zone="data"`) where the market's own is. West of Brussels the two differ in the last hour of a Sunday."""
    built_in = tso_keys(zone, freq)
    assert built_in == keys_by_hand(zone, freq)
    own = tso_keys(zone, freq, info=InformationSet("12:00", zone, rules={COLUMN: DATA_WEEK}))
    assert own == keys_by_hand(zone, freq, floor=None)
    assert built_in <= own and len(own - built_in) == brussels


@pytest.mark.parametrize(
    ("zone", "area"), [("Europe/Lisbon", "PT"), ("Europe/Dublin", "IE"), ("Europe/Helsinki", "FI")]
)
def test_on_fridays_at_noon_the_whole_next_week_is_out_by_the_market_s_week(zone, area, single_process):
    """The study's form: issued on Fridays for D+3 (Monday) to D+9 (Sunday). By the source's rule (`with_source_rules`, as a
    `Workflow` gives it) or one of the data's week every value of next week is out in every zone. The built-in rule, never earlier
    than the Brussels week, keeps Lisbon's and Dublin's D+9 unpublished: a daily row is read at its last hour, Monday in Brussels."""
    source = EntsoeSource(area, api_key="test-key", type=["load"])
    DataPipeline(sources=[source], timezone=zone)
    week = {(day, 0, h) for day in ("2024-01-19", "2024-01-26") for h in range(3, 10)}
    for info in (
        InformationSet("12:00", zone).with_source_rules([source]),
        InformationSet("12:00", zone, rules={COLUMN: DATA_WEEK}),
    ):
        assert tso_keys(zone, "1D", issue_days=["friday"], horizons=range(3, 10), info=info) == week
    built_in = tso_keys(zone, "1D", issue_days=["friday"], horizons=range(3, 10))
    assert built_in == (week if zone == "Europe/Helsinki" else {key for key in week if key[2] != 9})


def test_the_helsinki_hour_dated_to_the_week_before_is_refused_at_raise():
    """Issued Monday 2024-01-15 at 12:00 Helsinki, h=7, period 0 is Monday 22 January 00:00 Helsinki, Sunday 23:00 in Brussels:
    the week published Friday 19 January, after the issue. The rule used to date it to the week published on the 12th."""
    index = pd.date_range("2024-01-01", periods=24 * 40, freq="h", tz="Europe/Helsinki")
    info = InformationSet("12:00", "Europe/Helsinki")
    with pytest.raises(InformationSetError, match=r"load_forecast_daily_max_d\+7"):
        info.check({(0, 7): [f"{COLUMN}_d+7"]}, "load_actual", "1h", index, "2024-01-15", "2024-01-15")
    info.check({(0, 6): [f"{COLUMN}_d+6"]}, "load_actual", "1h", index, "2024-01-15", "2024-01-15")  # Sunday 21st: out


@pytest.mark.parametrize("zone", ["Europe/Helsinki", "Europe/Lisbon"])
def test_newest_targets_of_a_weekly_target_read_the_market_s_week(zone):
    """`newest_target="published"` walks up to the newest target out at the issue: on Thursday 18 January the values up to
    Sunday 21st (k = 3), and Monday 22nd only after Friday 19th, in every period of Helsinki, where the Brussels week gave period 0
    k = 4 (a look-ahead). In Lisbon the built-in rule's period 23 is Monday in Brussels, so k = 2 there, as the Brussels week
    gave it; a rule of the data's week gives k = 3."""
    index = pd.date_range("2023-12-01", periods=24 * 70, freq="h", tz=zone)
    days = list(pd.date_range("2024-01-15", "2024-01-28").date)
    thursday = days.index(datetime.date(2024, 1, 18))
    for info, floor in (
        (InformationSet("12:00", zone), BRUSSELS),
        (InformationSet("12:00", zone, rules={COLUMN: DATA_WEEK}), None),
    ):
        found = info.newest_targets(COLUMN, "1h", index, days, 7)
        # A weekly value is never out before an older one, so the newest is the last out, capped at horizon - 1.
        known = np.stack([by_hand_cells(zone, "1h", days, k, "12:00", zone, floor=floor) for k in range(-1, 7)])
        newest = np.where(known, np.arange(-1, 7)[:, None, None], -1).max(axis=0)
        assert np.array_equal(found, newest), floor
        last = 2 if zone == "Europe/Lisbon" and floor else 3
        assert found[:, thursday].tolist() == [3] * 23 + [last], floor


# ---------------------------------------------------------------------------
# The publication instant, a user's rule, the source's rule, chains
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("zone", "issue", "out"), [("Europe/Helsinki", "10:30", False), ("Europe/Lisbon", "09:30", True)]
)
def test_friday_s_publication_is_10_brussels_whatever_the_data_zone(zone, issue, out):
    """Issued at 10:30 in Helsinki, 09:30 Brussels, next week isn't out; at 09:30 in Lisbon, 10:30 Brussels, it is. Publishing at
    10:00 on the data's clock would be a look-ahead in Helsinki and too strict in Lisbon."""
    info = InformationSet(issue, zone)
    for freq in ("1D", "1h"):
        known, skipped, days = known_cells(info, COLUMN, zone, freq, "january", 3)
        on_friday = [day.weekday() == 4 for day in days]
        assert (known[:, on_friday] == out).all(), freq
        expected = by_hand_cells(zone, freq, days, 3, issue, zone)
        assert np.array_equal(known | skipped, expected | skipped), freq


# ---------------------------------------------------------------------------
# A frame in another zone than the market's
# ---------------------------------------------------------------------------


def converted_frame(market: str, zone: str, first: str) -> pd.DataFrame:
    """`tso_frame` of `market`'s hours, each `_d+k` the ordinal of the market's local date, then converted to `zone`: what
    `DataPipeline(timezone=None)` gives, A31 stamped at the market's midnight on a UTC index."""
    return tso_frame(market, "1h", first=first).tz_convert(zone)


@pytest.mark.parametrize(
    ("market", "zone", "first", "issue_zone"),
    [
        # 14 keys read a value published after the issue when the week was UTC's
        ("Europe/Warsaw", "UTC", "2024-01-13", "Europe/Warsaw"),
        ("Europe/Warsaw", "UTC", "2024-06-08", "Europe/Warsaw"),
        ("Europe/Warsaw", "Etc/GMT-1", "2024-06-08", "Europe/Warsaw"),  # no warning about the index at all
        ("Europe/Helsinki", "UTC", "2024-01-13", "Europe/Helsinki"),
        ("Europe/Lisbon", "UTC", "2024-06-08", "Europe/Lisbon"),
        # Issued in UTC: the data's week and the issue zone's are both UTC's, and Brussels' week is Warsaw's
        ("Europe/Warsaw", "UTC", "2024-01-13", "UTC"),
        ("Europe/Warsaw", "UTC", "2024-06-08", "UTC"),
    ],
)
def test_a_frame_behind_its_market_reads_the_market_s_week(market, zone, first, issue_zone, single_process):
    """A frame whose clock is behind the market's holds each A31 value of the market's date: Warsaw's Monday from 23:00Z on
    Sunday. Read in the data's dates that hour was Sunday's, published a week early. The built-in rule reads the later of the data's
    week, the issue zone's and Brussels': with the issue in the market's zone, or a market on Brussels' dates, that is the market's
    week, never earlier than Brussels' (Lisbon's 22:00Z on Sunday is Monday in Brussels). Every key exists exactly there."""
    frame = converted_frame(market, zone, first)
    test = tuple(str((pd.Timestamp(first) + pd.Timedelta(days=d)).date()) for d in (2, 15))
    report = (
        ModelPipeline(information_set=InformationSet("12:00", issue_zone), availability="raise")
        .add_model(NaiveModel([TSO], name="TSO"))
        .run(frame, target="y", freq="1h", test=test, horizon=HORIZON)
    )
    keys = {}
    for record in report.refs["TSO"].iter_records():
        read = datetime.date.fromordinal(int(record["prediction"]))  # the market's date whose value the row holds
        keys[(record["run_date"], record["hour"], record["horizon"])] = read
        assert published(read) <= issued(record["run_date"], "12:00", issue_zone), record
    expected = set()
    for row in frame.index[(frame.index >= pd.Timestamp(test[0], tz=zone))]:
        day = row.tz_localize(None).date()
        if day > datetime.date.fromisoformat(test[1]):
            break
        for horizon in range(1, HORIZON + 1):
            read = datetime.date.fromordinal(int(frame.loc[row, f"{COLUMN}_d+{horizon}"]))
            week = max(read, (row + pd.Timedelta(days=horizon)).tz_convert(BRUSSELS).date())  # no switch in these weeks
            if published(week) <= issued(day, "12:00", issue_zone):
                expected.add((day.isoformat(), row.hour, horizon))
    assert set(keys) == expected


@pytest.mark.parametrize(
    ("market", "zone", "issue_zone"),
    [("Europe/Warsaw", "Asia/Tokyo", "Europe/Warsaw"), ("Europe/Lisbon", "Europe/Lisbon", "Europe/Brussels")],
)
def test_where_neither_zone_is_the_market_s_the_week_is_never_early(market, zone, issue_zone):
    """A frame ahead of its market (Warsaw's hours on Tokyo's clock), or a Lisbon frame issued on Brussels time: the later of the
    two weeks may be a week too late (Lisbon's last hour of a Sunday is Monday in Brussels), never early."""
    frame = converted_frame(market, zone, "2024-01-13")
    info = InformationSet("12:00", issue_zone)
    days = pd.date_range("2024-01-15", "2024-01-28", freq="D")
    clock = info._issue_clock(days, frame.index, "1h")
    strict = 0
    for horizon in range(1, HORIZON + 1):
        known = clock.available(info._resolve_for(f"{COLUMN}_d+{horizon}", 60), np.arange(24), 60) <= clock.issue
        for d, day in enumerate(days):
            for period in range(24):
                row = pd.Timestamp(day + pd.Timedelta(hours=period)).tz_localize(zone)
                read = datetime.date.fromordinal(int(frame.loc[row, f"{COLUMN}_d+{horizon}"]))
                out = published(read) <= issued(day.date(), "12:00", issue_zone)
                assert out or not known[period, d], (day.date(), period, horizon)
                strict += int(out and not known[period, d])
    assert strict > 0  # too strict somewhere: neither zone is the market's


@pytest.mark.parametrize("freq", ["1D", "1h"])
def test_a_user_s_weekly_rule_keeps_the_week_of_its_own_zone(freq):
    """`Availability.weekly(..., timezone=zone)` publishes and dates the week in `zone`, as it always did; `week_zone` names
    another zone for the week, the publication staying in `timezone`."""
    helsinki_week = InformationSet(
        "12:00", "Europe/Warsaw", rules={"tso": Availability.weekly("friday", "10:00", "Europe/Helsinki")}
    )
    named = InformationSet(
        "12:00", "Europe/Warsaw", rules={"tso": Availability.weekly("friday", "10:00", week_zone="Europe/Helsinki")}
    )
    brussels_week = InformationSet("12:00", "Europe/Helsinki", rules={"tso": Availability.weekly("friday", "10:00")})

    def out_in_helsinki(day):  # Friday 10:00 Helsinki before the Helsinki week of `day`
        return published(day).tz_localize(None).tz_localize("Europe/Helsinki")

    for window in ("january", "spring", "autumn"):
        for horizon in (3, 7):
            cases = [
                (helsinki_week, "Europe/Warsaw", out_in_helsinki, lambda t, z: t.tz_convert("Europe/Helsinki")),
                (named, "Europe/Warsaw", published, lambda t, z: t.tz_convert("Europe/Helsinki")),
                (brussels_week, "Europe/Helsinki", published, lambda t, z: t.tz_convert("Europe/Brussels")),
            ]
            for info, zone, out, week_clock in cases:
                index = frame_index(zone, freq, window)
                days = pd.date_range(*WINDOWS[window], freq="D")
                clock = info._issue_clock(days, index, freq)
                periods = np.arange(periods_per_day(freq))
                step = _STEP_MINUTES[freq]
                known = clock.available(info._resolve_for(f"tso_d+{horizon}", step), periods, step) <= clock.issue
                skipped = clock.skipped(periods, step)
                expected = np.zeros_like(known)
                for d, day in enumerate(days.date):
                    for p in periods:
                        if skipped[p, d]:
                            continue
                        # The row's delivery instant, its date on the week's clock (the last slot of a daily row's date).
                        wall = pd.Timestamp(day + datetime.timedelta(days=horizon))
                        wall += pd.Timedelta(hours=23) if freq == "1D" else pd.Timedelta(minutes=int(p) * step)
                        instant = wall.tz_localize(zone, ambiguous=False, nonexistent="shift_forward")
                        delivery = week_clock(instant, zone).date()
                        expected[p, d] = out(delivery) <= issued(day.isoformat(), "12:00", zone)
                wrong = np.argwhere((known != expected) & ~skipped)
                assert not len(wrong), (zone, window, horizon, [(str(days[d].date()), int(p)) for p, d in wrong[:4]])


def test_the_source_s_rule_reads_the_bound_market_s_week_on_any_index():
    """An `EntsoeSource` stamps A31 at its bound market's midnight, so its rule reads the week in that zone, even on a UTC
    index, where the data's dates would put Monday's first hour of Warsaw on Sunday. It is published at 10:00 Brussels."""
    source = EntsoeSource("PL", api_key="test-key", type=["load"])
    DataPipeline(sources=[source], timezone="Europe/Warsaw")
    rule = InformationSet().with_source_rules([source]).resolve(COLUMN).rule
    assert (rule.week_zone, rule.timezone, rule.time) == ("Europe/Warsaw", "Europe/Brussels", "10:00")

    info = InformationSet("12:00", "Europe/Warsaw").with_source_rules([source])
    utc = pd.date_range("2024-01-01", periods=24 * 40, freq="h", tz="UTC")
    days = pd.date_range("2024-01-15", "2024-01-18", freq="D")
    clock = info._issue_clock(days, utc, "1h")
    known = clock.available(info._resolve_for(f"{COLUMN}_d+4", 60), np.arange(24), 60) <= clock.issue
    # Issued Wednesday 17 January, + 4 days at 23:00Z is Monday 22 January 00:00 in Warsaw: published Friday 19th, after the
    # issue; at 22:00Z it is still Sunday 21st there, published on the 12th.
    assert not known[23, 2] and known[22, 2]


@pytest.mark.parametrize(("market", "zone"), [("FI", "Europe/Helsinki"), ("PT", "Europe/Lisbon")])
def test_the_source_s_rule_publishes_at_10_brussels(market, zone):
    source = EntsoeSource(market, api_key="test-key", type=["load"])
    DataPipeline(sources=[source], timezone=zone)
    for issue, out in (("09:30", False), ("10:30", True)):
        info = InformationSet(issue, "Europe/Brussels").with_source_rules([source])
        known, _, days = known_cells(info, COLUMN, zone, "1h", "january", 3)
        assert (known[:, [day.weekday() == 4 for day in days]] == out).all(), issue


def test_a_chain_of_weekly_rules_reads_its_periods_on_the_week_s_dates():
    """Each rule of a chain holds for the values whose delivery date is in its period: for a weekly rule a date of its week's
    zone. Helsinki's Monday 22 January 00:00 is Sunday in Brussels, but a date of the second rule here, published Thursday."""
    chain = [
        Availability.weekly("friday", "10:00", week_zone="data").during(valid_until="2024-01-21"),
        Availability.weekly("thursday", "10:00", week_zone="data").during(valid_from="2024-01-22"),
    ]
    info = InformationSet("12:00", "Europe/Helsinki", rules={COLUMN: chain})

    def out(day):
        if day <= datetime.date(2024, 1, 21):
            return published(day)
        return published(day) - pd.Timedelta(days=1)  # Thursday

    for freq in ("1h", "15min", "1D"):
        for horizon in (3, 4, 7):
            known, skipped, days = known_cells(info, COLUMN, "Europe/Helsinki", freq, "january", horizon)
            expected = by_hand(days, known.shape[0], horizon, "12:00", "Europe/Helsinki", out=out)
            wrong = np.argwhere((known != expected) & ~skipped)
            assert not len(wrong), (freq, horizon, [(days[d], int(p)) for p, d in wrong[:4]])


# ---------------------------------------------------------------------------
# The floor: never earlier than the week of the hour's Brussels date
# ---------------------------------------------------------------------------

FLOOR_WINDOW = ("2025-01-06", "2025-01-26")  # three January weeks
CET = {"DE_LU": "Europe/Berlin", "AT": "Europe/Vienna", "PL": "Europe/Warsaw"}
YEAR = ("2025-01-01", "2025-12-31")  # both switches


def floor_index(market: str, frame_zone, freq: str, first: str, last: str) -> pd.DatetimeIndex:
    """`market`'s rows from 3 days before `first` to 12 after `last` (at noon for a daily frame), on `frame_zone`'s clock."""
    start = pd.Timestamp(first) - pd.Timedelta(days=3)
    end = pd.Timestamp(last) + pd.Timedelta(days=12)
    if freq == "1D":
        index = (pd.date_range(start, end, freq="D") + pd.Timedelta(hours=12)).tz_localize(market)
    else:
        index = pd.date_range(start.tz_localize(market), end.tz_localize(market), freq=freq, inclusive="left")
    return index if frame_zone is None else index.tz_convert(frame_zone)


def week_instants(info: InformationSet, index, freq: str, first: str, last: str) -> tuple:
    """The check's availability instants of `COLUMN_d+k`, k = 0 to 9, as [k, period, issue day], and the issue instants."""
    days = pd.date_range(first, last, freq="D")
    clock = info._issue_clock(days, index, freq)
    step = _STEP_MINUTES[freq]
    periods = np.arange(periods_per_day(freq))
    names = [f"{COLUMN}_d+{k}" if k else COLUMN for k in range(HORIZON + 1)]
    return np.stack([clock.available(info._resolve_for(name, step), periods, step) for name in names]), clock.issue


def market_truth(market: str, frame_zone, first: str, last: str, issue_zone: str) -> np.ndarray:
    """Whether the value of each hourly cell of `market`'s frame on `frame_zone`'s clock is out at noon in `issue_zone`, as
    [k, period, issue day]: by the market's own week, the truth."""
    days = pd.date_range(first, last).date
    zone = frame_zone or market
    return np.stack(
        [by_hand_cells(zone, "1h", days, k, "12:00", issue_zone, market=market, floor=None) for k in range(HORIZON + 1)]
    )


def early_on_a_utc_frame(info: InformationSet) -> list:
    """A Warsaw frame converted to UTC, issued at 12:00 UTC: the cells of `load_forecast_daily_max_d+k`, k = 0 to 7, called known
    before Friday's 10:00 Brussels publication of the Warsaw week they hold."""
    first, last = FLOOR_WINDOW
    index = pd.date_range(
        (pd.Timestamp(first) - pd.Timedelta(days=3)).tz_localize("Europe/Warsaw"),
        (pd.Timestamp(last) + pd.Timedelta(days=12)).tz_localize("Europe/Warsaw"),
        freq="h",
        inclusive="left",
    ).tz_convert("UTC")
    days = pd.date_range(first, last, freq="D")
    clock = info._issue_clock(days, index, "1h")
    early = []
    for k in range(8):
        name = f"load_forecast_daily_max_d+{k}" if k else "load_forecast_daily_max"
        found = clock.available(info._resolve_for(name, 60), np.arange(24), 60)
        for d, day in enumerate(days):
            for p in range(24):
                if found[p, d] > clock.issue[d]:
                    continue
                local = (day + pd.Timedelta(days=k, hours=p)).tz_localize("UTC").tz_convert("Europe/Warsaw")
                date = local.tz_localize(None).normalize()
                friday = date - pd.Timedelta(days=date.weekday() + 3) + pd.Timedelta(hours=10)
                if friday.tz_localize(BRUSSELS) > (day + pd.Timedelta(hours=12)).tz_localize("UTC"):
                    early.append((str(day.date()), p, name))
    return early


def test_a31_on_a_utc_frame_issued_in_utc_is_never_read_before_its_friday():
    """A Warsaw frame converted to UTC, issued at 12:00 UTC: `_data_weeks` reads UTC's dates and the issue zone's, UTC's too, so
    by the data's week alone (`week_zone="data"`, the built-in rule before the floor) the hour from 23:00Z on Sunday is dated to
    the week before and `load_forecast_daily_max_d+3`, issued on Thursday, is called known though Friday's publication of its
    week is a day later (15 cells in three January weeks; a strict xfail in `tests/test_known_issues.py` until this fix). The
    built-in rule reads Brussels' week too, Warsaw's: none."""
    assert len(early_on_a_utc_frame(InformationSet("12:00", "UTC", rules={COLUMN: DATA_WEEK}))) == 15
    early = early_on_a_utc_frame(InformationSet("12:00", "UTC"))
    assert early == [], f"{len(early)} cells known before their week was published, e.g. {early[:3]}"


@pytest.mark.parametrize("area", list(CET))
@pytest.mark.parametrize("freq", ["1D", "1h", "15min"])
def test_on_a_cet_market_s_frame_every_instant_is_the_one_it_was(area, freq):
    """DE_LU, AT and PL over 2025, `_d+0` to `_d+9`: every availability instant of the built-in rule equals the data-week rule's
    (the rule before the floor) and the Brussels-week rule's (the one before that) to the bit, since Brussels' dates are theirs at
    every instant: on a frame in the market's zone issued on its clock or Brussels', and at 1h and 15min on one left in UTC issued on
    either, whose week was the issue zone's."""
    zone = CET[area]
    cases = [(None, zone), (None, BRUSSELS)] + ([] if freq == "1D" else [("UTC", zone), ("UTC", BRUSSELS)])
    for frame_zone, issue_zone in cases:
        index = floor_index(zone, frame_zone, freq, *YEAR)
        new, _ = week_instants(InformationSet("12:00", issue_zone), index, freq, *YEAR)
        for rule in (DATA_WEEK, BRUSSELS_WEEK):
            old, _ = week_instants(InformationSet("12:00", issue_zone, rules={COLUMN: rule}), index, freq, *YEAR)
            assert np.array_equal(old, new), (frame_zone, issue_zone, rule.week_zone)


FLOOR_MARKETS = ["Europe/Madrid", "Europe/Warsaw", "Europe/Helsinki", "Europe/Lisbon", "Europe/Dublin"]
FLOOR_FRAMES = [
    None,
    "Europe/Lisbon",
    "Europe/London",
    "America/New_York",
    "UTC",
    "Etc/GMT-1",
    "Europe/Brussels",
    "Europe/Helsinki",
    "Asia/Tokyo",
]


@pytest.mark.parametrize("market", FLOOR_MARKETS)
def test_the_built_in_week_is_the_later_of_the_data_s_week_and_the_brussels_week(market):
    """Whatever the frame's zone and the issue clock (Brussels, UTC, New York, the frame's), every instant of the built-in rule is
    the later of the data-week rule's and the Brussels-week rule's, to the bit: never earlier than either."""
    first, last = FLOOR_WINDOW
    for frame_zone in FLOOR_FRAMES:
        index = floor_index(market, frame_zone, "1h", first, last)
        for issue_zone in dict.fromkeys((BRUSSELS, "UTC", "America/New_York", frame_zone or market)):
            found = {
                name: week_instants(InformationSet("12:00", issue_zone, rules=rules), index, "1h", first, last)[0]
                for name, rules in (
                    ("built-in", None),
                    ("data", {COLUMN: DATA_WEEK}),
                    ("brussels", {COLUMN: BRUSSELS_WEEK}),
                )
            }
            assert np.array_equal(found["built-in"], np.maximum(found["data"], found["brussels"])), (
                frame_zone,
                issue_zone,
            )


@pytest.mark.parametrize(
    ("market", "frame_zone", "issue_zone", "early", "stricter"),
    [
        ("Europe/Warsaw", "UTC", "UTC", (21, 0), 21),  # the known issue: Warsaw's Monday 00:00 is 23:00Z on Sunday
        ("Europe/Helsinki", "UTC", "UTC", (42, 21), 21),  # Helsinki's 00:00 (22:00Z) is Sunday in Brussels too
        ("Europe/Helsinki", "UTC", "Europe/Helsinki", (0, 0), 0),  # the issue zone's week is the market's
        ("Europe/Lisbon", None, "Europe/Lisbon", (0, 0), 21),  # Lisbon's 23:00 on Sunday is Monday in Brussels
        ("Europe/Dublin", None, "Europe/Dublin", (0, 0), 21),
        ("Europe/Madrid", "Europe/Lisbon", "Europe/Lisbon", (21, 0), 21),  # a frame west of its market
        ("Europe/Warsaw", "America/New_York", "America/New_York", (126, 0), 126),
        ("Europe/Warsaw", None, "America/New_York", (0, 0), 0),  # the data's week is the market's
    ],
)
def test_a_frame_away_from_its_market_reads_no_week_earlier_than_the_brussels_week(
    market, frame_zone, issue_zone, early, stricter
):
    """Issued at noon, `_d+0` to `_d+9` over three January weeks: the cells called known before the market's week was out, by the
    data-week rule and by the built-in rule, which calls none that the Brussels week doesn't (Helsinki's first hour of a Monday on a
    UTC frame issued in UTC stays early, as it always was by the Brussels week; the source's rule is exact there), and the cells the
    floor made unknown: the early ones, and west of Brussels the last hour of a Sunday, a week too strict."""
    first, last = FLOOR_WINDOW
    index = floor_index(market, frame_zone, "1h", first, last)
    truth = market_truth(market, frame_zone, first, last, issue_zone)
    known = {}
    for name, rules in (("built-in", None), ("data", {COLUMN: DATA_WEEK}), ("brussels", {COLUMN: BRUSSELS_WEEK})):
        found, issue = week_instants(InformationSet("12:00", issue_zone, rules=rules), index, "1h", first, last)
        known[name] = found <= issue[None, None, :]
    assert (int((known["data"] & ~truth).sum()), int((known["built-in"] & ~truth).sum())) == early
    assert not (known["built-in"] & ~known["brussels"]).any()
    assert not (known["built-in"] & ~known["data"]).any()  # nothing became known
    assert int((known["data"] & ~known["built-in"]).sum()) == stricter


@pytest.mark.parametrize(
    ("area", "market", "first"),
    [
        ("PL", "Europe/Warsaw", "2025-01-06"),
        ("FI", "Europe/Helsinki", "2025-01-06"),
        ("PT", "Europe/Lisbon", "2025-06-02"),
    ],
)
def test_the_source_s_rule_is_exact_on_a_utc_frame_issued_in_utc(area, market, first):
    """An `EntsoeSource` stamps A31 at its bound market's midnight and its rule reads the week in that zone, so it has no gap to
    close: on the market's frame converted to UTC and issued in UTC, every cell is known exactly when the market's week is out
    (Helsinki's first hour of a Monday, which the built-in rule reads as early as the Brussels week did, and Lisbon's 22:00Z on
    Sunday in summer, which the built-in rule reads a week late)."""
    source = EntsoeSource(area, api_key="test-key", type=["load"])
    DataPipeline(sources=[source], timezone=market)
    last = str((pd.Timestamp(first) + pd.Timedelta(days=20)).date())
    index = floor_index(market, "UTC", "1h", first, last)
    found, issue = week_instants(InformationSet("12:00", "UTC").with_source_rules([source]), index, "1h", first, last)
    assert np.array_equal(found <= issue[None, None, :], market_truth(market, "UTC", first, last, "UTC"))


@pytest.mark.parametrize(
    ("market", "frame_zone", "issue_zone"),
    [
        ("Europe/Warsaw", "UTC", "UTC"),  # the UTC week alone: early there, as it always was
        ("Europe/Lisbon", None, "Europe/Lisbon"),  # Lisbon's own week, exact
        ("Europe/Lisbon", "UTC", "Europe/Lisbon"),
        ("Europe/Helsinki", "Etc/GMT-1", "Europe/Helsinki"),
        ("Europe/Warsaw", "America/New_York", BRUSSELS),
    ],
)
def test_a_user_s_data_week_rule_reads_the_data_s_and_the_issue_zone_s_weeks_as_it_always_did(
    market, frame_zone, issue_zone
):
    """`week_zone="data"` reads the later of the data's and the issue zone's weeks, nothing else: no Brussels week is added, so
    every instant equals the later of the two rules naming those zones, and with the issue in the data's zone that zone's alone."""
    first, last = FLOOR_WINDOW
    index = floor_index(market, frame_zone, "1h", first, last)
    data_zone = frame_zone or market

    def instants(week_zone):
        rules = {COLUMN: Availability.weekly("friday", "10:00", week_zone=week_zone)}
        return week_instants(InformationSet("12:00", issue_zone, rules=rules), index, "1h", first, last)[0]

    assert np.array_equal(instants("data"), np.maximum(instants(data_zone), instants(issue_zone)))
    if issue_zone == data_zone:
        assert np.array_equal(instants("data"), instants(data_zone))
    if market == "Europe/Lisbon" and frame_zone is None:
        truth = market_truth(market, frame_zone, first, last, issue_zone)
        found, issue = week_instants(
            InformationSet("12:00", issue_zone, rules={COLUMN: DATA_WEEK}), index, "1h", first, last
        )
        assert np.array_equal(found <= issue[None, None, :], truth)


def test_the_built_in_rule_reads_the_later_of_the_data_s_week_and_brussels_and_publishes_in_brussels():
    for name in ("load_forecast_daily_min", "load_forecast_daily_max"):
        rule = default_rules()[name]
        assert (rule.kind, rule.weekday, rule.time, rule.timezone, rule.week_zone) == (
            "weekly",
            "friday",
            "10:00",
            BRUSSELS,
            LATER_OF_DATA_AND_RULE,
        )
        assert rule.describe().endswith("following week of the data's local dates, never before Europe/Brussels dates")
        assert rule.to_dict()["week_zone"] == "later_of_data_and_rule"  # what `training_cut` records
        assert Availability.from_dict(rule.to_dict()) == rule


def test_a_known_only_run_written_with_the_data_week_refuses_to_resume(tmp_path, single_process):
    """`training_cut["known_only"]` records each column's rule without its note and class: the rule before the floor has
    `week_zone` "data", today's "later_of_data_and_rule", so results written before refuse to resume rather than mix the two. A
    sequence model records the rules of its series the same way (`training_cut["history"]`)."""
    from epftoolbox2.models.base import BaseModel
    from epftoolbox2.results.manifest import ManifestMismatchError

    old = InformationSet("12:00", "Europe/Helsinki", rules={COLUMN: DATA_WEEK})
    tso_keys("Europe/Helsinki", "1h", info=old, save_dir=str(tmp_path))
    manifest = json.loads(next(tmp_path.glob("*.manifest.json")).read_text())
    assert manifest["training_cut"]["known_only"]["rules"][f"{COLUMN}_d+1"] == {
        "kind": "weekly",
        "weekday": "friday",
        "time": "10:00",
        "timezone": BRUSSELS,
        "week_zone": "data",
    }
    with pytest.raises(ManifestMismatchError, match="training_cut"):
        tso_keys("Europe/Helsinki", "1h", save_dir=str(tmp_path))
    series = SimpleNamespace(names=[f"{COLUMN}_d+3"])
    recorded = [
        BaseModel._history_rules_of(series, info, "1h")["rules"][f"{COLUMN}_d+3"]["week_zone"]
        for info in (old, InformationSet("12:00", "Europe/Helsinki"))
    ]
    assert recorded == ["data", "later_of_data_and_rule"]


# ---------------------------------------------------------------------------
# The parameter
# ---------------------------------------------------------------------------


def test_week_zone_is_a_weekly_rule_s_and_round_trips():
    rule = Availability.weekly("friday", "10:00", week_zone="data")
    assert rule.to_dict() == {
        "kind": "weekly",
        "weekday": "friday",
        "time": "10:00",
        "timezone": "Europe/Brussels",
        "week_zone": "data",
    }
    assert Availability.from_dict(rule.to_dict()) == rule
    assert "week_zone" not in Availability.weekly().to_dict()  # a file without it reads as it always did
    assert rule.describe() == "published Friday 10:00 Europe/Brussels for the following week of the data's local dates"
    named = Availability.weekly(week_zone="Europe/Lisbon")
    assert named.describe() == "published Friday 10:00 Europe/Brussels for the following week of Europe/Lisbon dates"
    later = Availability.weekly("friday", "10:00", week_zone="later_of_data_and_rule")
    assert default_rules()[COLUMN].week_zone == later.week_zone  # the built-in A31 rule's
    assert later.to_dict()["week_zone"] == "later_of_data_and_rule"
    assert Availability.from_dict(later.to_dict()) == later
    assert later.describe() == (
        "published Friday 10:00 Europe/Brussels for the following week of the data's local dates, never before Europe/Brussels "
        "dates"
    )
    with pytest.raises(ValueError, match="week_zone"):
        Availability("published", time="10:00", week_zone="data")
    with pytest.raises(ValueError, match="time zone"):
        Availability.weekly(week_zone="Mars/Olympus")


def test_a_weekly_rule_with_week_zone_round_trips_through_yaml(tmp_path):
    rule = Availability.weekly("friday", "09:00", "Europe/Lisbon", week_zone="data")
    info = InformationSet("12:00", "Europe/Lisbon", rules={"tso": rule})
    ModelPipeline(information_set=info).add_model(NaiveModel(["tso_d+{horizon}"])).save(tmp_path / "mp.yaml")
    loaded = ModelPipeline.load(tmp_path / "mp.yaml").information_set
    assert loaded.to_dict() == info.to_dict() and loaded.resolve("tso").rule == rule
