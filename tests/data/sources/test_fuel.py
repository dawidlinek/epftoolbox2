"""FuelSource core: release instants, the as-known step, staleness, DST days, sub-range fetches, rules, YAML.

Nothing here touches the network: a fake provider with synthetic values is put into the catalogue."""

import logging

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel.spec import FuelSeries, Provider, Release, as_known, issue_instants
from epftoolbox2.data.sources.fuel import FuelSource, series_catalogue
from epftoolbox2.information_set import InformationSet, InformationSetError, source_rules
from epftoolbox2.pipelines import DataPipeline

BRUSSELS = "Europe/Brussels"
WARSAW = "Europe/Warsaw"


class FakeProvider(Provider):
    name = "fake"
    attribution = "Fake data"

    def __init__(self, data):
        self.data = data
        self.calls = []

    def fetch(self, http, series, since, until):
        self.calls.append((tuple(s.id for s in series), since, until))
        return {s.id: self.data[s.id] for s in series}


def daily(start, values):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"), dtype=float)


DAILY = FuelSeries(
    id="fake_daily",
    provider="fake",
    key="d",
    unit="EUR/MWh",
    period="day",
    release=Release("after_day", days_after=1, time="00:00", zone=BRUSSELS),
    max_age=5,
    vintage="snapshot",
    description="fake daily series",
)
MONTHLY = FuelSeries(
    id="fake_monthly",
    provider="fake",
    key="m",
    unit="USD/t",
    period="month",
    release=Release("monthly", months_after=1, day_of_month=10, time="00:00", zone="UTC"),
    max_age=75,
    vintage="latest_revision",
    description="fake monthly series",
)


@pytest.fixture
def fake(monkeypatch):
    data = {
        # one value per weekday in March 2024, weekends missing (values = day of month)
        "fake_daily": pd.Series(
            {d: float(d.day) for d in pd.date_range("2024-02-01", "2024-11-30", freq="D") if d.weekday() < 5}
        ),
        "fake_monthly": pd.Series(
            [100.0 + i for i in range(12)], index=pd.date_range("2024-01-01", periods=12, freq="MS")
        ),
    }
    provider = FakeProvider(data)
    monkeypatch.setitem(_fuel.CATALOGUE, "fake_daily", DAILY)
    monkeypatch.setitem(_fuel.CATALOGUE, "fake_monthly", MONTHLY)
    monkeypatch.setitem(_fuel.PROVIDERS, "fake", provider)
    return provider


# -- Release ------------------------------------------------------------------------------------------------------


def test_after_day_release_is_the_wall_clock_in_its_zone():
    release = Release("after_day", days_after=2, time="06:00", zone="Europe/Berlin")
    winter, summer = release.instants(pd.DatetimeIndex(["2024-01-10", "2024-07-10"]))
    assert winter == pd.Timestamp("2024-01-12 05:00", tz="UTC")
    assert summer == pd.Timestamp("2024-07-12 04:00", tz="UTC")


def test_monthly_release_is_the_given_day_of_a_later_month():
    release = Release("monthly", months_after=1, day_of_month=10, time="12:00", zone="UTC")
    got = release.instants(pd.DatetimeIndex(["2024-01-01", "2024-12-01", "2024-02-15"]))
    assert list(got) == [
        pd.Timestamp("2024-02-10 12:00", tz="UTC"),
        pd.Timestamp("2025-01-10 12:00", tz="UTC"),
        pd.Timestamp("2024-03-10 12:00", tz="UTC"),  # a mid-month label still belongs to its month
    ]


def test_release_on_a_repeated_hour_takes_the_later_instant_and_a_missing_hour_moves_forward():
    release = Release("after_day", days_after=0, time="02:30", zone=BRUSSELS)
    autumn, spring = release.instants(pd.DatetimeIndex(["2024-10-27", "2024-03-31"]))
    assert autumn == pd.Timestamp("2024-10-27 01:30", tz="UTC")  # 02:30 CET, the second occurrence
    assert spring == pd.Timestamp("2024-03-31 01:00", tz="UTC")  # 03:00 CEST, after the gap


def test_issue_on_a_missing_or_repeated_hour_takes_the_earlier_instant():
    autumn, spring = issue_instants(pd.DatetimeIndex(["2024-10-27", "2024-03-31"]), "02:30", BRUSSELS)
    assert autumn == pd.Timestamp("2024-10-27 00:30", tz="UTC")  # 02:30 CEST, the first occurrence
    assert spring < pd.Timestamp("2024-03-31 01:00", tz="UTC")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "weekly"},
        {"time": "24:00"},
        {"zone": "Mars/Base"},
        {"days_after": -1},
        {"kind": "monthly", "months_after": 0},
        {"kind": "monthly", "day_of_month": 31},
        {"days_after": 1.5},
    ],
)
def test_invalid_release_is_refused(kwargs):
    with pytest.raises(ValueError):
        Release(**kwargs)


def test_override_records_that_it_is_one():
    base = Release("after_day", days_after=2, note="measured")
    changed = base.with_overrides({"days_after": 1})
    assert changed.days_after == 1 and "override" in changed.note
    with pytest.raises(ValueError, match="Unknown Release field"):
        base.with_overrides({"lag": 1})


# -- as_known -----------------------------------------------------------------------------------------------------


def test_value_is_known_only_from_its_release_instant():
    obs = daily("2024-03-04", [10.0, 11.0])  # Monday, Tuesday
    release = Release("after_day", days_after=1, time="11:00", zone=BRUSSELS)
    days = pd.DatetimeIndex(["2024-03-04", "2024-03-05", "2024-03-06"])
    early, _, _ = as_known(obs, DAILY, release, days, "10:59", BRUSSELS, 5)
    late, ages, _ = as_known(obs, DAILY, release, days, "11:00", BRUSSELS, 5)
    np.testing.assert_array_equal(early, [np.nan, np.nan, 10.0])
    np.testing.assert_array_equal(late, [np.nan, 10.0, 11.0])
    np.testing.assert_array_equal(ages, [np.nan, 1.0, 1.0])


def test_weekend_carries_friday_with_growing_age_then_goes_stale():
    obs = daily("2024-03-08", [8.0])  # Friday, nothing after
    days = pd.date_range("2024-03-09", "2024-03-16", freq="D")
    values, ages, stale = as_known(obs, DAILY, DAILY.release, days, "11:45", BRUSSELS, 5)
    np.testing.assert_array_equal(ages, [1, 2, 3, 4, 5] + [np.nan] * 3)
    np.testing.assert_array_equal(values, [8.0] * 5 + [np.nan] * 3)
    assert list(stale) == list(days[5:])


def test_a_value_dated_today_or_later_is_never_used():
    obs = daily("2024-03-04", [1.0, 2.0, 3.0])
    values, _, _ = as_known(
        obs,
        DAILY,
        Release("after_day", days_after=0, time="18:00"),
        pd.DatetimeIndex(["2024-03-05"]),
        "11:45",
        BRUSSELS,
        5,
    )
    assert values[0] == 1.0  # 2024-03-05's own value comes at 18:00, after the 11:45 issue


def test_monthly_value_switches_on_the_release_day():
    obs = pd.Series([100.0, 101.0], index=pd.DatetimeIndex(["2024-01-01", "2024-02-01"]))
    days = pd.DatetimeIndex(["2024-02-09", "2024-02-10", "2024-03-09", "2024-03-10"])
    values, ages, _ = as_known(obs, MONTHLY, MONTHLY.release, days, "11:45", BRUSSELS, 75)
    np.testing.assert_array_equal(values, [np.nan, 100.0, 100.0, 101.0])
    np.testing.assert_array_equal(
        ages, [np.nan, 10.0, 38.0, 10.0]
    )  # D minus the month's last day (2024 is a leap year)


@pytest.mark.parametrize("day", ["2024-03-31", "2024-10-27"])
def test_dst_days_use_the_local_issue_wall_clock(day):
    # released 11:00 Brussels on the DST day itself: known at an 11:45 issue, not at 10:45
    obs = pd.Series([5.0], index=pd.DatetimeIndex([pd.Timestamp(day) - pd.Timedelta(days=1)]))
    release = Release("after_day", days_after=1, time="11:00", zone=BRUSSELS)
    at_1145, _, _ = as_known(obs, DAILY, release, pd.DatetimeIndex([day]), "11:45", BRUSSELS, 5)
    at_1045, _, _ = as_known(obs, DAILY, release, pd.DatetimeIndex([day]), "10:45", BRUSSELS, 5)
    assert at_1145[0] == 5.0 and np.isnan(at_1045[0])


def test_market_zone_decides_the_issue_instant():
    # released 11:00 Brussels (10:00 UTC): an 11:45 issue in Brussels (10:45 UTC) or Lisbon (11:45 UTC) sees it,
    # one in Helsinki (09:45 UTC) does not
    obs = daily("2024-03-04", [1.0])
    release = Release("after_day", days_after=1, time="11:00", zone=BRUSSELS)
    day = pd.DatetimeIndex(["2024-03-05"])
    for zone, known in {BRUSSELS: True, "Europe/Lisbon": True, "Europe/Helsinki": False}.items():
        value = as_known(obs, DAILY, release, day, "11:45", zone, 5)[0][0]
        assert bool(value == 1.0) is known, zone


def test_duplicate_periods_and_tz_aware_periods_are_refused():
    dup = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2024-03-04", "2024-03-04"]))
    with pytest.raises(ValueError, match="duplicate"):
        as_known(dup, DAILY, DAILY.release, pd.DatetimeIndex(["2024-03-06"]), "11:45", BRUSSELS, 5)
    aware = pd.Series([1.0], index=pd.DatetimeIndex(["2024-03-04"], tz="UTC"))
    with pytest.raises(ValueError, match="naive"):
        as_known(aware, DAILY, DAILY.release, pd.DatetimeIndex(["2024-03-06"]), "11:45", BRUSSELS, 5)


def test_missing_values_are_not_observations():
    obs = pd.Series([7.0, np.nan], index=pd.DatetimeIndex(["2024-03-04", "2024-03-05"]))
    values, ages, _ = as_known(obs, DAILY, DAILY.release, pd.DatetimeIndex(["2024-03-07"]), "11:45", BRUSSELS, 5)
    assert values[0] == 7.0 and ages[0] == 3


# -- FuelSource ---------------------------------------------------------------------------------------------------


def utc(value):
    value = pd.Timestamp(value)
    return value.tz_convert("UTC") if value.tzinfo else value.tz_localize("UTC")


def run(source, start, end):
    return source.fetch(utc(start), utc(end))


def test_columns_and_every_row_of_a_day_carry_that_days_value(fake):
    source = FuelSource(["fake_daily", "fake_monthly"], timezone=WARSAW)
    df = run(source, "2024-03-04 23:00", "2024-03-06 23:00")
    assert list(df.columns) == ["fuel_fake_daily", "fuel_fake_daily_age", "fuel_fake_monthly", "fuel_fake_monthly_age"]
    assert str(df.index.tz) == "UTC" and len(df) == 48
    local = df.index.tz_convert(WARSAW)
    for day, expected in {"2024-03-05": 4.0, "2024-03-06": 5.0}.items():
        rows = df[local.strftime("%Y-%m-%d") == day]
        assert len(rows) == 24 and (rows["fuel_fake_daily"] == expected).all()
    assert (df["fuel_fake_monthly"] == 100.0).all()  # January; February is released only on 10 March


def test_a_sub_range_gives_the_same_values_as_a_larger_range(fake):
    source = FuelSource(["fake_daily", "fake_monthly"], timezone=WARSAW, freq="15min")
    whole = run(source, "2024-03-20", "2024-06-10")
    part = run(source, "2024-04-29 22:00", "2024-05-02 22:00")
    pd.testing.assert_frame_equal(part, whole.loc[part.index])


def test_lookback_covers_the_staleness_limit(fake):
    source = FuelSource(["fake_monthly"], timezone=WARSAW)
    run(source, "2024-05-01", "2024-05-02")
    _, since, until = fake.calls[-1]
    assert since <= pd.Timestamp("2024-05-01") - pd.Timedelta(days=75 + 31)
    assert until == pd.Timestamp("2024-05-02")  # 2024-05-02 00:00 UTC is already 02:00 on the 2nd in Warsaw


def test_daily_rows_and_age_switch(fake):
    df = run(FuelSource("fake_daily", timezone=BRUSSELS, freq="1D", age=False), "2024-03-08 23:00", "2024-03-12 23:00")
    assert list(df.columns) == ["fuel_fake_daily"]
    assert list(df["fuel_fake_daily"]) == [8.0, 8.0, 8.0, 11.0]  # Sat, Sun, Mon carry Friday's; Tue has Monday's


def test_staleness_limit_by_series_and_warning(fake, caplog):
    fake.data["fake_daily"] = daily("2024-03-01", [1.0])
    source = FuelSource("fake_daily", timezone=BRUSSELS, freq="1D", max_age={"fake_daily": 2})
    source.logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING):
            df = run(source, "2024-03-01 23:00", "2024-03-05 23:00")
    finally:
        source.logger.removeHandler(caplog.handler)
    assert list(df["fuel_fake_daily"].isna()) == [False, False, True, True]
    np.testing.assert_array_equal(df["fuel_fake_daily_age"], [1, 2, np.nan, np.nan])
    assert "older than 2 days" in caplog.text


def test_release_override_moves_values_and_reaches_the_rule(fake):
    source = FuelSource("fake_daily", timezone=BRUSSELS, freq="1D", release={"fake_daily": {"days_after": 2}})
    df = run(source, "2024-03-05 23:00", "2024-03-06 23:00")
    assert df["fuel_fake_daily"].iloc[0] == 4.0  # 2024-03-06 sees Monday's value only
    assert "override" in source_rules([source])["fuel_fake_daily"].note


def test_revisable_series_marks_recent_rows_unsettled(fake):
    today = pd.Timestamp.now(tz="UTC").normalize()
    fake.data["fake_monthly"] = pd.Series(
        [1.0, 2.0],
        index=pd.DatetimeIndex([today - pd.Timedelta(days=400), today - pd.Timedelta(days=60)])
        .to_period("M")
        .to_timestamp(),
    )
    source = FuelSource("fake_monthly", timezone="UTC", freq="1D")
    df = run(source, today - pd.Timedelta(days=200), today)
    settled = pd.Timestamp(df.attrs["settled_until"])
    assert today - pd.Timedelta(days=121) <= settled <= today - pd.Timedelta(days=119)
    snapshot = run(FuelSource("fake_daily", timezone="UTC", freq="1D"), "2024-03-01", "2024-03-05")
    assert "settled_until" not in snapshot.attrs


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"series": []}, "at least one"),
        ({"series": ["nope"]}, "unknown series"),
        ({"series": ["fake_daily", "fake_daily"]}, "twice"),
        ({"series": ["fake_daily"], "issue_time": "25:00"}, "HH:MM"),
        ({"series": ["fake_daily"], "freq": "7min"}, "freq"),
        ({"series": ["fake_daily"], "max_age": 0}, "max_age"),
        ({"series": ["fake_daily"], "max_age": {"fake_monthly": 3}}, "not requested"),
        ({"series": ["fake_daily"], "release": {"fake_monthly": {}}}, "not requested"),
        ({"series": ["fake_daily"], "prefix": "a-b"}, "prefix"),
    ],
)
def test_invalid_configuration(fake, kwargs, message):
    with pytest.raises(ValueError, match=message):
        FuelSource(**kwargs)


def test_standalone_without_zone_raises(fake):
    with pytest.raises(ValueError, match="time zone"):
        run(FuelSource("fake_daily"), "2024-03-01", "2024-03-02")


def test_pipeline_zone_is_inherited_and_enters_the_cache_key(fake):
    source = FuelSource("fake_daily")
    DataPipeline(sources=[source], timezone=WARSAW)
    assert source.market_timezone == WARSAW
    assert source.get_cache_config()["zone"] == WARSAW
    with pytest.raises(ValueError, match="does not match"):
        DataPipeline(sources=[FuelSource("fake_daily", timezone=BRUSSELS)], timezone=WARSAW)


def test_yaml_round_trip(fake, tmp_path):
    source = FuelSource(
        ["fake_daily"],
        issue_time="10:30",
        max_age={"fake_daily": 3},
        release={"fake_daily": {"time": "06:00"}},
        prefix="f",
    )
    path = tmp_path / "p.yaml"
    DataPipeline(sources=[source], timezone=WARSAW).save(path)
    loaded = DataPipeline.load(path).sources[0]
    assert isinstance(loaded, FuelSource)
    for name in ("series", "issue_time", "timezone", "freq", "prefix", "age", "max_age", "release"):
        assert getattr(loaded, name) == getattr(source, name), name


# -- rules --------------------------------------------------------------------------------------------------------


HOURLY_WARSAW = pd.date_range("2024-03-01", periods=24 * 30, freq="h", tz=WARSAW)


def test_rules_are_published_at_the_issue_time_with_the_series_vintage(fake):
    source = FuelSource(["fake_daily", "fake_monthly"], timezone=WARSAW, issue_time="10:30")
    rules = source_rules([source])
    assert set(rules) == {"fuel_fake_daily", "fuel_fake_daily_age", "fuel_fake_monthly", "fuel_fake_monthly_age"}
    rule = rules["fuel_fake_monthly"]
    assert (rule.kind, rule.time, rule.days_before, rule.timezone, rule.vintage) == (
        "published",
        "10:30",
        0,
        WARSAW,
        "latest_revision",
    )
    assert rules["fuel_fake_daily"].vintage == "snapshot"


def test_check_accepts_an_issue_at_or_after_the_source_and_refuses_an_earlier_one(fake):
    source = FuelSource(["fake_daily"], timezone=WARSAW, issue_time="11:45")
    expanded = {(p, 1): ["fuel_fake_daily", "fuel_fake_daily_age", "fuel_fake_daily_d-1"] for p in range(24)}
    InformationSet("11:45", WARSAW).with_source_rules([source]).check(
        expanded, "price", "1h", HOURLY_WARSAW, "2024-03-10", "2024-03-12", check_target=False
    )
    with pytest.raises(InformationSetError, match="fuel_fake_daily"):
        InformationSet("09:00", WARSAW).with_source_rules([source]).check(
            expanded, "price", "1h", HOURLY_WARSAW, "2024-03-10", "2024-03-12", check_target=False
        )


def test_series_catalogue_lists_every_series(fake):
    table = series_catalogue()
    assert {"fake_daily", "fake_monthly"} <= set(table["id"])
    assert {"id", "provider", "unit", "period", "release", "max_age", "vintage"} <= set(table.columns)


@pytest.mark.parametrize(
    "freq, index", [("1h", HOURLY_WARSAW), ("1D", pd.date_range("2024-03-01", periods=30, freq="D", tz=WARSAW))]
)
def test_a_lead_is_the_value_as_known_tomorrow_and_is_refused(fake, freq, index):
    # LagTransformer(lags=[-1]) on a FuelSource column reads the next day's row: the value as known at the issue time
    # on D+1, after the issue on D. Unshifted and `_d-1` pass; `_d+1` (and `_d+2`) must not.
    source = FuelSource(["fake_daily"], timezone=WARSAW, freq=freq)
    info = InformationSet("11:45", WARSAW).with_source_rules([source])
    periods = range(24) if freq == "1h" else [0]
    for name in ("fuel_fake_daily", "fuel_fake_daily_d-1", "fuel_fake_daily_age"):
        violations, _ = info.violations(
            {(p, 1): [name] for p in periods}, "price", freq, index, "2024-03-10", "2024-03-12", check_target=False
        )
        assert not violations, name
    for name in ("fuel_fake_daily_d+1", "fuel_fake_daily_d+2", "fuel_fake_daily_age_d+1"):
        violations, _ = info.violations(
            {(p, 1): [name] for p in periods}, "price", freq, index, "2024-03-10", "2024-03-12", check_target=False
        )
        assert violations, name
