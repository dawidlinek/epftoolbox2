"""One-off holidays (a state funeral, a centenary, a bridge day a decree makes a day off) are known only from their
announcement; regular holidays stay known in advance. PL 2018-11-12 (act of 2018-11-07) and GB 2022-09-19 (announced
2022-09-10) once read as known by `is_holiday_d+7` issued before."""

import logging

import holidays
import numpy as np
import pandas as pd
import pytest

import epftoolbox2.data.sources._one_off_holidays as one_off
from epftoolbox2.data.sources.calendar import COUNTRY_DATA, CalendarSource
from epftoolbox2.information_set import (
    Availability,
    InformationSet,
    InformationSetError,
    known_in_advance,
    perturb_recent,
    source_rules,
)
from epftoolbox2.models import OLSModel
from epftoolbox2.models._history import HistorySpec
from epftoolbox2.pipelines import DataPipeline, ModelPipeline
from tests.synthetic import calendar_shift


pytestmark = pytest.mark.filterwarnings("ignore:The rules of .* change over time")


def late(country, zone, issue, horizon, frame_zone=None, region=None, start="2014-12-01", end="2019-03-01"):
    """Whether `is_holiday_d+horizon` issued on `issue` is read as known too late, under the rules of a CalendarSource."""
    source = CalendarSource(country=country, region=region, holidays="binary", timezone=zone)
    info = InformationSet("11:45", frame_zone or zone).with_source_rules([source])
    index = pd.date_range(start, end, freq="1h", tz=frame_zone or zone)
    violations, unknown = info.violations(
        {(12, horizon): [f"is_holiday_d+{horizon}"]}, "price", "1h", index, issue, issue, check_target=False
    )
    assert not unknown
    return bool(violations)


@pytest.mark.parametrize(
    "issue, horizon, expected",
    [
        ("2018-11-05", 7, True),  # the law is of 2018-11-07
        ("2018-11-06", 6, True),
        ("2018-11-07", 5, True),  # known from the end of the day of the act, not at 11:45 of it
        ("2018-11-08", 4, False),
        ("2018-11-05", 6, False),  # reads 2018-11-11, a Sunday: no one-off in it
    ],
)
def test_polish_independence_day_2018(issue, horizon, expected):
    assert late("PL", "Europe/Warsaw", issue, horizon) is expected


@pytest.mark.parametrize(
    "issue, horizon, expected", [("2022-09-09", 10, True), ("2022-09-10", 9, True), ("2022-09-11", 8, False)]
)
def test_state_funeral_2022(issue, horizon, expected):
    assert late("GB", "Europe/London", issue, horizon, start="2022-08-01", end="2022-10-30") is expected


def test_regular_holiday_stays_known_in_advance():
    # 2019-11-11 is a regular holiday: known at any horizon, in any zone of the frame.
    assert not late("PL", "Europe/Warsaw", "2019-11-04", 7, start="2019-10-01", end="2019-12-31")
    assert not late("PL", "Europe/Warsaw", "2019-01-01", 100, start="2018-12-01", end="2019-12-31")


def test_regular_holiday_of_the_one_off_year_is_still_known_in_advance():
    # 2018-11-01 (All Saints) and 2018-12-25 sit in the same year as the one-off.
    assert not late("PL", "Europe/Warsaw", "2018-10-01", 31, start="2018-09-01", end="2018-12-31")
    assert not late("PL", "Europe/Warsaw", "2018-12-01", 24, start="2018-09-01", end="2018-12-31")


def test_the_hours_around_the_day_in_a_utc_frame_are_not_unknown():
    # A UTC frame: local 2018-11-13 00:00 is 2018-11-12 23:00 UTC. No hour of the days around the one-off is "never known".
    for issue, horizon in (("2018-11-10", 3), ("2018-11-11", 2), ("2018-11-12", 1), ("2018-11-12", 0)):
        assert not late("PL", "Europe/Warsaw", issue, horizon, frame_zone="UTC", start="2018-10-01", end="2018-12-31")


def test_the_chain_leaves_values_of_the_calendar_unchanged():
    source = CalendarSource(country="PL", holidays="binary", timezone="Europe/Warsaw")
    a = source.fetch(pd.Timestamp("2018-11-01", tz="UTC"), pd.Timestamp("2018-11-20", tz="UTC"))
    source_rules([source])
    b = source.fetch(pd.Timestamp("2018-11-01", tz="UTC"), pd.Timestamp("2018-11-20", tz="UTC"))
    pd.testing.assert_frame_equal(a, b)


def test_a_country_without_one_off_days_keeps_the_static_rule():
    assert "is_holiday" not in source_rules([CalendarSource(country="FR", holidays="binary")])


def test_prefixed_calendar_columns_get_the_rule():
    source = CalendarSource(country="PL", holidays="onehot", prefix="pl_", timezone="Europe/Warsaw")
    rules = source_rules([source])
    assert {"pl_is_holiday", "pl_holiday_name", "pl_holiday_*"} <= set(rules)
    for name in ("pl_is_holiday", "pl_holiday_name", "pl_holiday_*"):
        assert "2018-11-12 to 2018-11-12" in rules[name].describe()
    assert rules["pl_weekday_name"].describe() == "known in advance"


def test_a_region_only_has_its_own_one_off_days():
    # Berlin's 2020-05-08 is no holiday elsewhere in Germany.
    assert source_rules([CalendarSource(country="DE", region="BY", holidays="binary")])  # 2017-10-31 is nationwide
    berlin = source_rules([CalendarSource(country="DE", region="BE", holidays="binary")])["is_holiday"]
    bavaria = source_rules([CalendarSource(country="DE", region="BY", holidays="binary")])["is_holiday"]
    assert "2020-05-08" in berlin.describe()
    assert "2020-05-08" not in bavaria.describe()


def test_reformation_day_2017_is_known_from_the_end_of_2016():
    # A day-ahead forecast of 2017-10-31 may use it, and so may any issued after the bound, 2016-12-30.
    for region in (None, "BY", "NW", "HH"):
        assert not late("DE", "Europe/Berlin", "2017-10-30", 1, region=region, start="2017-09-01", end="2017-12-01")
    assert late("DE", "Europe/Berlin", "2016-12-30", 305, start="2016-12-01", end="2017-12-01")
    assert not late("DE", "Europe/Berlin", "2016-12-31", 304, start="2016-12-01", end="2017-12-01")


def test_a_one_off_that_is_a_regular_holiday_of_the_region_stays_static():
    # 31 October is a holiday every year in five states: 2017 is no news there. In Hamburg it is one from 2018 only.
    for region in ("BB", "MV", "SN", "ST", "TH"):
        assert "is_holiday" not in source_rules([CalendarSource(country="DE", region=region, holidays="binary")]), (
            region
        )
        assert not late("DE", "Europe/Berlin", "2016-10-31", 365, region=region, start="2016-10-01", end="2017-12-01")
    hamburg = source_rules([CalendarSource(country="DE", region="HH", holidays="binary")])["is_holiday"]
    assert "2017-10-31 to 2017-10-31" in hamburg.describe()


def test_a_regular_holiday_under_another_name_stays_a_one_off(monkeypatch):
    # The one-off names the day differently, so `holiday_name` and the one-hot columns do change with it.
    source = CalendarSource(country="DE", region="SN", holidays="name")

    def renamed(years):
        calendar = source._holiday_calendar([])
        calendar.special_public_holidays = {2017: (10, 31, "Jubilee")}
        assert list(calendar) == [] and "2017-10-31" in calendar  # filled in as it is read
        return calendar

    assert one_off.announcements("DE", "SN", renamed) == {"2017-10-31": "2016-12-30"}


@pytest.mark.parametrize("day", ["2015-01-02", "2015-03-02", "2015-09-21", "2015-12-31"])
def test_bulgarian_days_off_2015_are_known_from_the_end_of_2014(day):
    span = dict(start="2014-12-01", end="2016-02-01")
    ahead = (pd.Timestamp(day) - pd.Timestamp("2014-12-31")).days
    assert late("BG", "Europe/Sofia", "2014-12-31", ahead, **span)
    assert not late("BG", "Europe/Sofia", "2015-01-01", ahead - 1, **span)


def test_every_day_of_the_table_has_a_date_before_it():
    """None (known on the day itself) is for a day no bound can be defended for: the docs name each, so list a new one there."""
    undated = {key for key, (announced, _) in one_off.ANNOUNCED.items() if announced is None}
    assert undated == {("ES", "Barcelona", "2016-02-12")}
    for (country, region, iso), (announced, _) in one_off.ANNOUNCED.items():
        assert announced is None or announced < iso, (country, region, iso)


def test_a_day_with_no_established_announcement_is_known_on_the_day_itself(monkeypatch):
    monkeypatch.setitem(one_off.ANNOUNCED, ("PL", None, "2018-11-12"), (None, "no source"))
    assert late("PL", "Europe/Warsaw", "2018-11-11", 1)
    assert not late("PL", "Europe/Warsaw", "2018-11-12", 0)


def test_a_day_the_table_lacks_warns_and_is_known_on_the_day_itself(monkeypatch, caplog):
    monkeypatch.delitem(one_off.ANNOUNCED, ("PL", None, "2018-11-12"))
    monkeypatch.setattr(one_off, "_warned", set())
    monkeypatch.setattr(one_off.logger, "propagate", True)
    with caplog.at_level(logging.WARNING):
        assert late("PL", "Europe/Warsaw", "2018-11-09", 3)
        assert not late("PL", "Europe/Warsaw", "2018-11-12", 0)
    assert any("2018-11-12" in r.getMessage() and "no announcement date" in r.getMessage() for r in caplog.records)


def _subdivisions(country):
    return [None, *sorted(type(holidays.country_holidays(country)).subdivisions)]


def test_every_one_off_day_of_the_installed_package_is_in_the_table():
    """A release of `holidays` that adds a one-off day fails here (the rule still falls back, with a warning): add its
    announcement date to `ANNOUNCED`, or None with the reason."""
    missing = []
    for country in COUNTRY_DATA:
        for region in _subdivisions(country):
            source = CalendarSource(country=country, region=region, holidays="binary")
            found = one_off.announcements(country, region, source._holiday_calendar)
            for iso in found:
                if (country, region, iso) not in one_off.ANNOUNCED and (country, None, iso) not in one_off.ANNOUNCED:
                    missing.append((country, region, iso))
    assert not missing


def test_every_table_entry_is_a_day_of_the_package():
    """No entry for a date the package no longer lists (a stale source row), but for those only another release has."""
    listed = set()
    for country in COUNTRY_DATA:
        for region in _subdivisions(country):
            source = CalendarSource(country=country, region=region, holidays="binary")
            listed |= {(country, iso) for iso in one_off.announcements(country, region, source._holiday_calendar)}
    other_release = {
        ("ES", "2016-02-12"),  # added after the lock's 0.87, as is the next
        ("GB", "2026-06-15"),
        ("HU", "2026-12-24"),  # a yearly holiday by 0.111, a day off by decree in 0.87
    }
    assert {(c, iso) for (c, _, iso) in one_off.ANNOUNCED} - other_release <= listed


# ---------------------------------------------------------------------------
# verify(): a calendar column counts as known in advance where its rule says so
# ---------------------------------------------------------------------------

POLAND = InformationSet("11:45", "Europe/Warsaw").with_source_rules(
    [CalendarSource(country="PL", holidays="binary", timezone="Europe/Warsaw")]
)


def polish_prices(start, end):
    """Hourly prices alone, and a `rebuild` that lags them and makes the holidays from the index."""
    index = pd.date_range(start, end, freq="1h", tz="Europe/Warsaw", inclusive="left")
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"price": 40 + 10 * np.sin(index.hour / 24 * 6.28) + rng.normal(0, 3, len(index))}, index=index)
    source = CalendarSource(country="PL", holidays="binary", weekday=False, timezone="Europe/Warsaw")

    def rebuild(frame, ahead=(1, 5, 7)):
        held = source.fetch(index[0].tz_convert("UTC"), index[-1].tz_convert("UTC") + pd.Timedelta(hours=1))
        flag = pd.Series(held["is_holiday"].to_numpy(dtype=float), index=frame.index)
        lagged = {f"is_holiday_d+{k}": calendar_shift(flag, k) for k in ahead}
        return frame.assign(
            is_holiday=flag, **lagged, **{f"price_d-{k}": calendar_shift(frame["price"], -k) for k in (1, 7)}
        )

    return raw, rebuild


def calendar_pipeline(predictors, info=POLAND, model=OLSModel):
    # At "warn" a holiday read too early runs, listed late.
    pipeline = ModelPipeline(information_set=info, availability="warn")
    return pipeline.add_model(model(predictors, training_window=30, name="OLS"))


@pytest.fixture
def one_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")


def test_verify_takes_an_ordinary_year_s_holidays_as_known_in_advance(one_process):
    raw, rebuild = polish_prices("2023-03-20", "2023-05-10")
    pipeline = calendar_pipeline(["price_d-1", "is_holiday_d+{horizon}"])
    report = pipeline.verify(raw, "2023-05-01", "2023-05-02", horizon=1, days=2, rebuild=rebuild)
    assert report.ok, report.problems()


@pytest.mark.parametrize("issue, ok", [("2018-11-07", False), ("2018-11-08", True)])
def test_verify_sees_no_static_holiday_in_a_one_off_day_before_its_announcement(one_process, issue, ok):
    # `is_holiday_d+5` of 2018-11-07 is 2018-11-12, unknown until the end of that day; on 11-08 every row read is known.
    raw, rebuild = polish_prices("2018-09-20", "2018-11-20")
    pipeline = calendar_pipeline(["price_d-1", "is_holiday_d+{horizon}"])
    report = pipeline.verify(raw, issue, issue, horizons=[5], days=1, rebuild=rebuild)
    assert report.checks[0].not_from_frame == ([] if ok else ["is_holiday_d+5"])
    assert report.ok is ok


@pytest.mark.parametrize(
    "rule",
    [list(POLAND.resolve("is_holiday").rule), Availability.published("00:00", 3650, timezone="Europe/Warsaw")],
    ids=["the calendar's own rules as a list", "ten years ahead"],
)
def test_verify_exempts_no_other_rule_that_isn_t_static(one_process, rule):
    raw, rebuild = polish_prices("2023-03-20", "2023-05-10")
    info = InformationSet("11:45", "Europe/Warsaw", rules={"is_holiday": rule})
    pipeline = calendar_pipeline(["price_d-1", "is_holiday_d+{horizon}"], info)
    report = pipeline.verify(raw, "2023-05-02", "2023-05-02", horizon=1, days=1, rebuild=rebuild)
    assert report.checks[0].not_from_frame == ["is_holiday_d+1"]
    assert not report.ok


class ReadsHolidays(OLSModel):
    """A model whose class says it reads the holidays up to the target day, as a sequence model does."""

    def _history_spec(self, target):
        return HistorySpec(168, ["is_holiday"], [], target)


@pytest.mark.parametrize("issue, unknown", [("2018-11-05", True), ("2018-11-08", False)])
def test_verify_reads_a_sequence_model_s_holidays_up_to_the_target_day(one_process, issue, unknown):
    raw, rebuild = polish_prices("2018-09-20", "2018-11-20")
    pipeline = calendar_pipeline(["price_d-1"], model=ReadsHolidays)
    report = pipeline.verify(raw, issue, issue, horizons=[7], days=1, rebuild=rebuild, co_batch=False, rerun=False)
    assert report.checks[0].not_from_frame == (["is_holiday"] if unknown else [])


def test_a_sequence_model_records_the_rule_over_time_only_where_there_are_one_offs():
    """What a resume compares: results written under the static rule could read a one-off day too early, so they are refused."""
    recorded = {}
    for country, region in (("PL", None), ("DE", "BY"), ("DE", "SN"), ("FR", None)):
        info = InformationSet().with_source_rules([CalendarSource(country=country, region=region, holidays="binary")])
        spec = ReadsHolidays(["price_d-1"], 30)._history_spec("price")
        recorded[country, region] = OLSModel._history_rules_of(spec, info, "1h")["rules"]["is_holiday"]
    assert recorded["FR", None] == recorded["DE", "SN"] == {"kind": "static"}
    assert [len(recorded[key]) for key in (("PL", None), ("DE", "BY"))] == [3, 3]


def test_known_in_advance_reads_the_rows_up_to_the_last_one_asked_for():
    index = pd.date_range("2018-10-01", "2018-12-01", freq="1h", tz="Europe/Warsaw")
    assert known_in_advance(POLAND, "is_holiday", index, ["2018-11-05"])
    assert not known_in_advance(POLAND, "is_holiday", index, ["2018-11-05"], last_row_day=7)
    assert known_in_advance(POLAND, "is_holiday", index, ["2018-11-05"], last_row_day=6)
    assert known_in_advance(POLAND, "is_holiday", index, ["2018-11-08"], last_row_day=7)
    assert not known_in_advance(POLAND, "is_holiday_d+7", index, ["2018-11-08", "2018-11-05"])  # every day counts
    assert known_in_advance(POLAND, "is_monday", index, ["2018-11-05"], last_row_day=7)
    assert not known_in_advance(POLAND, "price", index, ["2018-11-05"])


def test_the_control_leaves_every_holiday_alone():
    raw, rebuild = polish_prices("2018-09-20", "2018-11-20")
    frame, columns = rebuild(raw), ["is_holiday", "is_holiday_d+5", "price_d-1"]
    for day in ("2018-10-31", "2018-11-08", "2018-11-09"):  # the act is of 11-07, so its day is news on 11-08
        _, counts, _ = perturb_recent(frame, day, POLAND, columns=columns)
        assert counts.pop("price_d-1") > 0
        assert counts == {}, day


@pytest.mark.parametrize("issue, horizon", [("2023-05-02", 1), ("2018-11-08", 5), ("2018-11-09", 5)])
def test_the_control_does_not_pass_through_holidays_alone(one_process, issue, horizon):
    # Nothing fresh reaches this model but the calendar, which says nothing about the boundary, on the day after an act either.
    day = pd.Timestamp(issue)
    raw, rebuild = polish_prices(str((day - pd.Timedelta(days=45)).date()), str((day + pd.Timedelta(days=12)).date()))
    pipeline = calendar_pipeline(["price_d-7", "is_holiday_d+{horizon}"])
    report = pipeline.verify(rebuild(raw), issue, issue, horizons=[horizon], days=1)
    assert report.checks[0].control.moved == []
    assert not report.ok


@pytest.mark.parametrize("as_function", [False, True])
def test_verify_looks_for_a_late_holiday_on_the_days_it_does_not_sample(one_process, as_function):
    # Of these issue days `is_holiday_d+7` is late on 2018-11-05 alone, which the two sampled ones miss.
    raw, rebuild = polish_prices("2018-08-20", "2018-12-05")
    names = ["price_d-1", "is_holiday_d+{horizon}"]
    pipeline = calendar_pipeline((lambda ctx: names) if as_function else names)
    report = pipeline.verify(rebuild(raw), "2018-10-20", "2018-11-20", horizons=[7], days=2, seed=0)
    assert "2018-11-05" not in report.issue_days
    assert report.status("OLS") == "leak"
    assert any("over the whole test period" in line and "is_holiday_d+7" in line for line in report.problems())
    other = pipeline.verify(rebuild(raw), "2018-11-06", "2018-11-20", horizons=[7], days=2, seed=0)
    assert other.ok, other.problems()


# ---------------------------------------------------------------------------
# Several calendars under one column name
# ---------------------------------------------------------------------------

WARSAW, LONDON = "Europe/Warsaw", "Europe/London"


def calendars(*countries, prefix=""):
    zones = {"PL": WARSAW, "GB": LONDON, "FR": "Europe/Paris"}
    return [CalendarSource(country=c, holidays="binary", timezone=zones[c], prefix=prefix) for c in countries]


def hours_late(info, column, issue, horizon, zone):
    index = pd.date_range("2018-01-01", "2022-12-31", freq="1h", tz=zone)
    lists = {(hour, horizon): [f"{column}_d+{horizon}"] for hour in range(24)}
    found, unknown = info.violations(lists, "price", "1h", index, issue, issue, check_target=False)
    assert not unknown
    return {use.period for use in found}


@pytest.mark.parametrize("prefix", ["", "cal_"])
@pytest.mark.parametrize(
    "calls", [["PL,GB"], ["PL", "GB"], ["GB", "PL"], ["PL", "FR", "GB"], ["PL", "GB", "FR"], ["GB,PL"]]
)
def test_calendars_told_one_after_another_keep_the_one_offs_of_each(calls, prefix):
    info = InformationSet("11:45", "Europe/Brussels")
    for countries in calls:
        info = info.with_source_rules(calendars(*countries.split(","), prefix=prefix))
    column, every_hour = f"{prefix}is_holiday", set(range(24))
    # All the hours of the day in its own market, whichever calendar's zone the rule is in, and none once it was announced.
    assert hours_late(info, column, "2018-11-05", 7, WARSAW) == every_hour
    assert hours_late(info, column, "2022-09-09", 10, LONDON) == every_hour
    assert hours_late(info, column, "2018-11-08", 4, WARSAW) == set()
    assert hours_late(info, column, "2022-09-12", 7, LONDON) == set()


def test_the_same_calendar_told_twice_changes_nothing():
    once = InformationSet().with_source_rules(calendars("PL"))
    twice = once.with_source_rules(calendars("PL"))
    assert twice.resolve("is_holiday").rule == once.resolve("is_holiday").rule
    both = once.with_source_rules(calendars("GB"))
    assert both.with_source_rules(calendars("GB")).resolve("is_holiday").rule == both.resolve("is_holiday").rule


def test_a_run_over_zones_refuses_the_first_market_s_one_off_told_in_its_own_call(one_process):
    raw, rebuild = polish_prices("2018-09-20", "2018-11-20")
    frame = rebuild(raw)
    info = InformationSet("11:45", "Europe/Brussels")
    for country in ("PL", "GB"):
        info = info.with_source_rules(calendars(country))
    pipeline = ModelPipeline(information_set=info, availability="raise")
    pipeline.add_model(OLSModel(["price_d-1", "is_holiday_d+{horizon}"], training_window=30, name="OLS"))
    zones = {"PL": frame, "GB": frame.tz_convert(LONDON)}
    with pytest.raises(InformationSetError, match="is_holiday_d\\+7"):
        pipeline.run(zones, "2018-11-05", "2018-11-05", horizons=[7])


def test_a_source_added_to_a_pipeline_gives_its_rule_in_the_pipeline_s_zone():
    # The rules are taken before the pipeline ran: the zone is bound when the source is added.
    pipeline = DataPipeline(timezone="Europe/Paris").add_source(CalendarSource("GB", holidays="binary", prefix="gb_"))
    info = InformationSet("11:45", "Europe/Brussels").with_source_rules(pipeline.sources)
    assert {rule.timezone for rule in info.resolve("gb_is_holiday").rule} == {"Europe/Paris"}
    assert hours_late(info, "gb_is_holiday", "2022-09-09", 10, "Europe/Paris") == set(range(24))


def test_a_source_of_another_zone_is_refused_when_added_and_not_kept():
    pipeline = DataPipeline(timezone="Europe/Paris")
    with pytest.raises(ValueError, match="does not match"):
        pipeline.add_source(CalendarSource("PL", timezone=WARSAW))
    assert pipeline.sources == []
