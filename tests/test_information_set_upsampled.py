"""A realised value spread by ResampleTransformer over finer slots is known after the end of its own period.

An hourly actual (ENTSO-E A16 load where it is hourly, A75 generation) on a 15-minute grid holds the 10:00-11:00 value in each
of 10:00, 10:15, 10:30 and 10:45, realised an hour after 11:00. Read as four quarter-hours, 10:15 was known at 11:30: the
check accepted `load_actual_h-2` at 12:15 for an 11:45 issue, and `newest_target="published"` trained on D's 10:00-10:30
targets. The frame records the periods its values came from (`df.attrs`), and every route by which a frame reaches a model
reads them there; an information set told the transformer (`with_source_rules`) answers for a frame that lost them. So a
15-minute model of an hourly series gets the hourly model's verdict to the period.
"""

import copy
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from epftoolbox2._native_periods import NATIVE_PERIODS_ATTR, native_periods_of
from epftoolbox2.data.sources import CsvSource
from epftoolbox2.data.transformers import (
    DailyProfileTransformer,
    DailyStatsTransformer,
    DSTNormalizeTransformer,
    ImputeTransformer,
    LagTransformer,
    LambdaTransformer,
    PeriodStatsTransformer,
    ResampleTransformer,
    RollingStatsTransformer,
    SolarGeometryTransformer,
    TimezoneTransformer,
)
from epftoolbox2.data.transformers.base import Transformer
from epftoolbox2.information_set import Availability, InformationSet, InformationSetError
from epftoolbox2.models import NaiveModel, OLSModel
from epftoolbox2.models.pooled import PooledModel
from epftoolbox2.pipelines import DataPipeline, ModelPipeline, Workflow
from epftoolbox2.results.manifest import ManifestMismatchError

ZONE = "Europe/Berlin"
LOAD = {"load_actual": Availability.realised("1h")}
STATIC = {"one": Availability.static()}
ISSUE = "2024-02-08"
FROM_NOON = set(
    range(48, 96)
)  # the quarter-hours whose `load_actual_h-2` is late for an 11:45 issue, as hours 12-23 are
SPREAD = "spread over the 15min grid"


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")


def _hourly(start="2024-01-01", end="2024-02-15", zone=ZONE, seed=0):
    hours = pd.date_range(start, end, freq="1h", tz=zone, inclusive="left")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"load_actual": 1000 + 100 * rng.standard_normal(len(hours))}, index=hours)


def _quarters(start="2024-01-01", end="2024-02-15", zone=ZONE, seed=2):
    quarters = pd.date_range(start, end, freq="15min", tz=zone, inclusive="left")
    return pd.DataFrame({"load_actual": np.random.default_rng(seed).standard_normal(len(quarters))}, index=quarters)


def _without_record(frame):
    """The frame as a CSV file or `pd.concat` gives it back: the values alone."""
    frame = frame.copy()
    frame.attrs = {}
    return frame


def _late(info, names, freq, index, start, end, periods):
    expanded = {(period, 1): list(names) for period in range(periods)}
    found, unknown = info.violations(expanded, "load_actual", freq, index, start, end, check_target=False)
    assert unknown == set()
    return sorted({(v.predictor, v.period) for v in found})


def _late_h2(info, index, start="2024-02-05", end="2024-02-09"):
    return {period for _, period in _late(info, ["load_actual_h-2"], "15min", index, start, end, 96)}


def _with_one(frame):
    """The frame with a constant input known in advance, `one_d+1`: what is left to move a forecast is the training targets."""
    return LagTransformer(columns=["one"], lags=[-1], freq="day").transform(frame.assign(one=1.0))


def _ols(newest_target="published", predictors=("one_d+1",), name="ols", window=7):
    return OLSModel(predictors=list(predictors), training_window=window, newest_target=newest_target, name=name)


def _until_12_30(horizon, hour):
    return ["one_d+1", *(["load_actual_h-2"] if hour < 51 else [])]


def _own_value_until_10(horizon, hour):
    """The target's own value of the period on D where its hour is over and out by 11:45, else yesterday's."""
    return ["one_d+1", "load_actual" if hour < 40 else "load_actual_d-1"]


def _quiet_run(pipeline, data, start=ISSUE, end=ISSUE, **kwargs):
    kwargs = {"target": "load_actual", "horizon": 1, "freq": "15min", **kwargs}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pipeline.run(data=data, test_start=start, test_end=end, **kwargs)


def _predictions(report):
    return report.predictions().set_index(["run_date", "hour"])["prediction"].sort_index()


def _moved(base, other):
    return sorted({hour for _, hour in base.index[(base - other).abs() > 1e-9]})


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("told_by", ["frame", "transformer"])
def test_an_upsampled_hourly_value_is_judged_as_the_hourly_model_judges_it(told_by):
    """The reproducer: `load_actual_h-2` at 12:15 reads 10:15, the hourly value of 10:00-11:00, known at 12:00. Every
    quarter-hour period p gets the verdict of the hourly period p // 4 on every issue day (12:00 to 23:45 late); from the
    index alone, three quarter-hours 12:00-12:30 pass."""
    hourly = _hourly("2024-02-01", "2024-02-12")
    resampler = ResampleTransformer(freq="15min")
    quarter = LagTransformer(columns=["load_actual"], lags=[8], freq="15min").transform(resampler.transform(hourly))
    untold = InformationSet("11:45", ZONE)
    told = untold.for_frame(quarter) if told_by == "frame" else untold.with_source_rules([resampler])

    hourly_lag = LagTransformer(columns=["load_actual"], lags=[2], freq="1h").transform(hourly)
    late_h = _late(untold, ["load_actual_h-2"], "1h", hourly_lag.index, "2024-02-05", "2024-02-09", 24)
    late_q = _late_h2(told, quarter.index)
    assert late_q == {p for p in range(96) if (p // 4) in {period for _, period in late_h}} == FROM_NOON
    assert FROM_NOON - _late_h2(untold, quarter.index) == {48, 49, 50}


@pytest.mark.parametrize("told_by", ["frame", "transformer"])
def test_the_newest_published_target_of_an_upsampled_series_is_the_hourly_one_on_dst_days_too(told_by):
    """`newest_target="published"`: each quarter-hour's newest target equals its hour's on the hourly frame, on every issue day
    of both 2024 switches; untold, 10:00-10:30 trained on D's own 10:xx targets (k = 0), realised at 12:00."""
    plain = InformationSet("11:45", ZONE)
    for start, end, first, last in (
        ("2024-02-20", "2024-04-05", "2024-03-28", "2024-04-02"),
        ("2024-09-20", "2024-11-05", "2024-10-25", "2024-10-30"),
    ):
        hourly = _hourly(start, end)
        resampler = ResampleTransformer(freq="15min")
        quarter = resampler.transform(hourly)
        told = plain.for_frame(quarter) if told_by == "frame" else plain.with_source_rules([resampler])
        days = pd.date_range(first, last, freq="D")
        k_q = told.newest_targets("load_actual", "15min", quarter.index, days, horizon=1)
        k_h = plain.newest_targets("load_actual", "1h", hourly.index, days, horizon=1)
        assert (k_q == np.repeat(k_h, 4, axis=0)).all()
        untold = plain.newest_targets("load_actual", "15min", quarter.index, days, horizon=1)
        assert (untold[40:43] == 0).all() and (k_q[40:43] == -1).all()


@pytest.mark.parametrize("day, hours", [("2024-03-31", 23), ("2024-10-27", 25)])
def test_a_daily_value_spread_over_hours_is_known_after_its_local_day(day, hours):
    """A daily realised total on an hourly grid: every hour of a 23- or 25-hour day, its first and its last, holds the day's
    value, known an hour after the next local midnight. Read as an hour, 05:00 was known at 07:00 of the day itself."""
    days = pd.date_range("2024-03-01" if hours == 23 else "2024-10-01", periods=40, freq="D", tz=ZONE)
    frame = ResampleTransformer(freq="1h").transform(pd.DataFrame({"load_actual": np.arange(40.0)}, index=days))
    assert (pd.Series(1, index=frame.index).groupby(frame.index.date).size()[pd.Timestamp(day).date()]) == hours
    info = InformationSet("11:45", ZONE)
    dates = pd.DatetimeIndex([pd.Timestamp(day)])

    def known(which):
        clock = which._issue_clock(dates, frame.index, "1h")
        return clock.available(which._resolve_for("load_actual", 60), np.array([5, 23]), 60)[:, 0]

    # Minutes on the issue clock from the day's own midnight: 01:00 of the next day is `hours` + 1 hours later.
    midnight = known(info)[1] + 0.0  # 23:00-24:00 ends at midnight in both readings
    assert (known(info.for_frame(frame)) == midnight).all()
    assert midnight == (hours + 1) * 60 and known(info)[0] == 7 * 60 - (24 - hours) * 60


# ---------------------------------------------------------------------------
# Nothing else moves
# ---------------------------------------------------------------------------


def test_frames_and_columns_with_no_spread_value_are_judged_bit_for_bit_as_before():
    """An hourly frame, a native 15-minute column next to an upsampled one, and a 15-minute column downsampled to hours (each hour
    complete, so it is known after the hour, as a native hourly one): told by frame or transformer, every availability is
    the untold one, and the column resolves to the same `repr` (the verdict caches' key)."""
    raw = _quarters("2024-02-20", "2024-04-05", seed=1)
    hourly_price = _hourly("2024-02-20", "2024-04-05").rename(columns={"load_actual": "price"})
    names = [
        "load_actual",
        "load_actual_h-2",
        "load_actual_d-1",
        "load_actual_day_max",
        "load_actual_hour_mean",
        "load_actual_s41",
        "load_actual_h05_d-1",
    ]
    days = pd.date_range("2024-03-28", "2024-04-02", freq="D")
    untold = InformationSet("11:45", ZONE, rules=LOAD)
    for freq, frame in (
        ("15min", raw.join(hourly_price, how="outer")),
        ("1h", raw),
        ("1h", _hourly("2024-02-20", "2024-04-05")),
    ):
        resampler = ResampleTransformer(freq=freq)
        out = resampler.transform(frame)
        assert native_periods_of(out)["load_actual"] == ()
        step = 15 if freq == "15min" else 60
        periods = np.arange(1440 // step)
        for told in (untold.for_frame(out), untold.with_source_rules([resampler])):
            for name in names if freq == "15min" else [n for n in names if "_s41" not in n]:
                col_t, col_u = told._resolve_for(name, step), untold._resolve_for(name, step)
                assert repr(col_t) == repr(col_u)
                clock_t = told._issue_clock(days, out.index, freq)
                clock_u = untold._issue_clock(days, out.index, freq)
                for row_day in (-1, 0):
                    assert np.array_equal(
                        clock_t.available(col_t, periods, step, row_day),
                        clock_u.available(col_u, periods, step, row_day),
                    )
            assert np.array_equal(
                told.newest_targets("load_actual", freq, out.index, days, horizon=1),
                untold.newest_targets("load_actual", freq, out.index, days, horizon=1),
            )


def test_a_native_quarter_hourly_run_is_the_same_file_with_the_record(tmp_path):
    """The forecasts and the manifest (its training cut has no `native_periods`) of native 15-minute data that went through
    ResampleTransformer next to an upsampled price are, byte for byte, those of the frame without a record."""
    frame = _quarters().join(_hourly(seed=4).rename(columns={"load_actual": "price"}), how="outer")
    frame = _with_one(ResampleTransformer(freq="15min").transform(frame))
    assert native_periods_of(frame)["price"] and native_periods_of(frame)["load_actual"] == ()
    info = InformationSet("11:45", ZONE, rules=STATIC)
    stored = []
    for name, data in (("with", frame), ("without", _without_record(frame))):
        _quiet_run(ModelPipeline(information_set=info).add_model(_ols()), data, save_dir=str(tmp_path / name))
        manifest = json.loads((tmp_path / name / "ols.manifest.json").read_text())
        manifest = {key: value for key, value in manifest.items() if key not in ("created_at", "updated_at")}
        stored.append((sorted((tmp_path / name / "ols.jsonl").read_text().splitlines()), manifest))
    assert stored[0] == stored[1]
    assert "native_periods" not in stored[0][1]["training_cut"]


def test_an_upsampled_column_under_another_rule_keeps_its_resolution_and_manifest():
    """An hourly day-ahead price on quarter-hours is published at 13:00 whatever its period: the column carries no record, so a
    manifest of `newest_target="published"` on it is as before."""
    quarter = ResampleTransformer(freq="15min").transform(_hourly().rename(columns={"load_actual": "price"}))
    info = InformationSet("11:45", ZONE)
    told = info.for_frame(quarter)
    assert repr(told._resolve_for("price", 15)) == repr(info._resolve_for("price", 15))
    assert _ols()._training_cut(told, "price", "15min") == _ols()._training_cut(info, "price", "15min")


def test_a_column_that_changes_resolution_is_read_at_each_part_s_own_period():
    """Hourly actuals up to 2024-02-05, quarter-hourly after: `load_actual_h-2` at 12:15 is late on the hourly days and known on
    the quarter-hourly ones (10:15-10:30 realised 11:30), so nothing is judged stricter than its data."""
    fine = _quarters("2024-02-05", "2024-02-15")
    frame = ResampleTransformer(freq="15min").transform(pd.concat([_hourly("2024-01-20", "2024-02-05"), fine]))
    told = InformationSet("11:45", ZONE).for_frame(frame)
    days = pd.date_range("2024-02-01", "2024-02-10", freq="D")
    clock = told._issue_clock(days, frame.index, "15min")
    known = clock.available(told.resolve("load_actual_h-2"), np.array([49]), 15)[0] <= clock.issue
    assert known.tolist() == [day >= pd.Timestamp("2024-02-05") for day in days]  # D 10:15 is quarter-hourly from 02-05


def test_a_gap_makes_no_value_longer_than_it_is():
    """An hour the feed skipped just before its last value, and the first quarter-hour after hourly data, are no coarser values: an
    hourly frame with a missing hour is judged as one without a record, and the first quarter-hour is known after itself."""
    for missing in (["08:00"], ["06:00", "07:00", "08:00"]):
        hourly = _hourly("2024-02-01", "2024-02-09 10:00")
        hourly.loc[[pd.Timestamp(f"2024-02-09 {hour}", tz=ZONE) for hour in missing], "load_actual"] = np.nan
        assert native_periods_of(ResampleTransformer(freq="1h").transform(hourly)) == {"load_actual": ()}
        (record,) = native_periods_of(ResampleTransformer(freq="15min").transform(hourly))["load_actual"]
        assert record.lengths == (60.0,)

    switch = pd.concat([_hourly("2024-01-20", "2024-02-05"), _quarters("2024-02-05", "2024-02-15")])
    (record,) = native_periods_of(ResampleTransformer(freq="15min").transform(switch))["load_actual"]
    midnight = pd.Timestamp("2024-02-05", tz=ZONE).value / 60_000_000_000
    assert record.end_of(np.array([midnight, midnight + 15.0])).tolist() == [midnight, midnight + 15.0]


def test_a_rule_on_a_feature_s_own_name_reads_the_periods_of_its_column():
    """`meter_s41` under a rule of its own, with none for `meter`: it holds the hourly value of 10:00-11:00 all the same."""
    hourly = _hourly("2024-02-01", "2024-02-12").rename(columns={"load_actual": "meter"})
    profile = DailyProfileTransformer(columns="meter", freq="15min")
    frame = profile.transform(ResampleTransformer(freq="15min").transform(hourly))
    info = InformationSet("11:45", ZONE, rules={"meter_s*": Availability.realised("1h")}).with_source_rules([profile])
    names = ["meter_s39", "meter_s41"]
    span = ("15min", frame.index, "2024-02-05", "2024-02-06", 1)
    assert _late(info.for_frame(frame), names, *span) == [("meter_s41", 0)]
    assert _late(info, names, *span) == []


# ---------------------------------------------------------------------------
# Chains of transformers
# ---------------------------------------------------------------------------


def test_profiles_and_aggregates_of_an_upsampled_column_read_its_hour():
    """A quarter-hour profile slot (`_s41`, 10:15 of D), an hour aggregate (`_hour_mean`, read at 10:45) and a day aggregate of
    an upsampled hourly column all read the hourly period, through what they were built from."""
    profile = DailyProfileTransformer(columns="load_actual", freq="15min")
    quarter = profile.transform(ResampleTransformer(freq="15min").transform(_hourly("2024-02-01", "2024-02-12")))
    untold = InformationSet("11:45", ZONE).with_source_rules([profile])
    told = untold.for_frame(quarter)
    names = ["load_actual_s39", "load_actual_s41", "load_actual_s42", "load_actual_s43"]
    assert _late(told, names, "15min", quarter.index, "2024-02-05", "2024-02-06", 1) == [
        ("load_actual_s41", 0),
        ("load_actual_s42", 0),
        ("load_actual_s43", 0),
    ]
    assert _late(untold, names, "15min", quarter.index, "2024-02-05", "2024-02-06", 1) == [("load_actual_s43", 0)]
    days = pd.DatetimeIndex(["2024-02-05"])
    clock = told._issue_clock(days, quarter.index, "15min")
    for name, at in (("load_actual_hour_mean", 12 * 60), ("load_actual_day_max", 25 * 60)):
        # The row of 10:15 (period 41) of D: the hour mean of 10:00-11:00 at 12:00, the day's maximum at 01:00 of D+1.
        assert (clock.available(told.resolve(name), np.array([41]), 15)[0] == at).all()


@pytest.mark.parametrize("keep_base", [True, False])
def test_a_lag_taken_before_resampling_reads_its_own_hour(keep_base):
    """`load_actual_h-2` lagged on the hourly frame, then spread: its 12:15 slot holds the value of 10:00-11:00, whether or not
    the frame still has `load_actual` itself."""
    lagged = LagTransformer(columns=["load_actual"], lags=[2], freq="1h").transform(_hourly("2024-02-01", "2024-02-12"))
    quarter = ResampleTransformer(freq="15min").transform(lagged if keep_base else lagged[["load_actual_h-2"]])
    assert _late_h2(InformationSet("11:45", ZONE).for_frame(quarter), quarter.index) == FROM_NOON


@pytest.mark.parametrize("order", ["resample_first", "normalize_first"])
@pytest.mark.parametrize("told_by", ["frame", "transformer"])
def test_a_naive_index_reads_the_record_on_its_own_clock(order, told_by):
    """DSTNormalizeTransformer's naive frame: the record of a resample before it (UTC) or after it (naive wall clock) puts the
    10:15 slot at 11:00, so `load_actual_h-2` is late from 12:00, as on the zoned frame."""
    hourly = _hourly("2024-02-01", "2024-02-12")
    resampler = ResampleTransformer(freq="15min")
    if order == "resample_first":
        frame = DSTNormalizeTransformer(freq="15min").transform(resampler.transform(hourly))
    else:
        frame = resampler.transform(DSTNormalizeTransformer(freq="1h").transform(hourly))
    assert native_periods_of(frame)["load_actual"][0].naive == (order == "normalize_first")
    frame = LagTransformer(columns=["load_actual"], lags=[8], freq="15min").transform(frame)
    info = InformationSet("11:45", ZONE)
    info = info.for_frame(frame) if told_by == "frame" else info.with_source_rules([resampler])
    assert _late_h2(info, frame.index) == FROM_NOON


@pytest.mark.parametrize("order", ["resample_first", "normalize_first"])
@pytest.mark.parametrize("freq, length", [("1h", 60), ("30min", 30)])
def test_the_hour_the_spring_switch_skips_ends_with_the_later_one_it_is_filled_from(order, freq, length):
    """`DSTNormalizeTransformer` fills 02:00-03:00 of 2024-03-31 with the mean of the slots before and after it, so its quarter-hours
    are known with the one from 03:00 on: at 04:00 of an hourly series. Resampled after it, they were read at 03:15."""
    source = _hourly("2024-03-25", "2024-04-03").resample(freq).ffill()
    resampler = ResampleTransformer(freq="15min")
    if order == "resample_first":
        frame = DSTNormalizeTransformer(freq="15min").transform(resampler.transform(source))
    else:
        frame = resampler.transform(DSTNormalizeTransformer(freq=freq).transform(source))
    info = InformationSet("11:45", ZONE, rules={"load_actual": Availability.realised("0h")}).for_frame(frame)
    clock = info._issue_clock(pd.DatetimeIndex(["2024-03-31"]), frame.index, "15min")
    known = clock.available(info.resolve("load_actual"), np.arange(4, 20), 15)[:, 0]
    # In minutes elapsed since midnight: 120 is the switch, 03:00 summer time.
    assert known[4:8].tolist() == [120 + length] * 4
    assert known[8:].tolist() == ((np.arange(120, 240, 15) // length + 1) * length).tolist()


def test_a_model_can_t_read_the_filled_hour_before_the_later_one_is_known():
    """`load_actual_h-8` at 10:00 is the filled 02:00 slot, half of it the load of 03:00-04:00, known at 05:00: an issue at 04:45
    was accepted, and the forecast moved with that hour."""
    hourly = _hourly("2024-02-25", "2024-04-03")
    frame = ResampleTransformer(freq="15min").transform(DSTNormalizeTransformer(freq="1h").transform(hourly))
    frame = LagTransformer(columns=["load_actual"], lags=[8], freq="1h").transform(frame)
    late = {}
    for issue in ("04:45", "05:05"):
        found, _ = (
            InformationSet(issue, ZONE, rules=LOAD)
            .for_frame(frame)
            .violations(
                {(40, 1): ["load_actual_h-8"]},
                "load_actual",
                "15min",
                frame.index,
                "2024-03-31",
                "2024-03-31",
                check_target=False,
            )
        )
        late[issue] = len(found)
    assert late == {"04:45": 1, "05:05": 0}


@pytest.mark.parametrize("how", [copy.deepcopy, copy.copy, InformationSet.copy])
def test_a_copy_made_before_the_data_pipeline_runs_learns_the_periods(how):
    """A frame that lost its record, judged by a copy told the transformers before they ran: a deep copy held its own, that never did."""
    resampler, lag = ResampleTransformer(freq="15min"), LagTransformer(columns=["load_actual"], lags=[2], freq="1h")
    copied = how(InformationSet("11:45", ZONE).with_source_rules([resampler, lag]))
    frame = _without_record(lag.transform(resampler.transform(_hourly())))
    assert _late_h2(copied.for_frame(frame), frame.index) == FROM_NOON


def test_a_deep_copy_of_what_holds_the_transformers_too_is_told_its_own():
    resampler = ResampleTransformer(freq="15min")
    info = InformationSet("11:45", ZONE).with_source_rules([resampler])
    for held in ([info, resampler], [resampler, info]):
        copied = copy.deepcopy(held)
        one, other = copied if isinstance(copied[0], InformationSet) else reversed(copied)
        assert one._resamplers == (other,) and other is not resampler


@pytest.mark.parametrize("stamps", ["utc", "naive"])
def test_a_time_zone_set_after_resampling_leaves_the_periods_where_they_are(stamps):
    """The frame resampled in UTC, or on a naive index TimezoneTransformer reads as UTC, then moved to Berlin: a daily value
    covers its UTC day, up to 01:00 Berlin, and an hourly one its own hour."""
    hourly = _hourly("2024-02-01", "2024-02-12", zone="UTC")
    if stamps == "naive":
        hourly.index = hourly.index.tz_localize(None)
    frame = TimezoneTransformer(ZONE).transform(ResampleTransformer(freq="15min").transform(hourly))
    info = InformationSet("11:45", ZONE).for_frame(frame)
    assert _late_h2(info, frame.index) == FROM_NOON

    daily = hourly.resample("1D").mean()
    frame = TimezoneTransformer(ZONE, daily_columns=[]).transform(ResampleTransformer(freq="1h").transform(daily))
    info = InformationSet("11:45", ZONE).for_frame(frame)
    clock = info._issue_clock(pd.DatetimeIndex(["2024-02-05"]), frame.index, "1h")
    at = clock.available(info.resolve("load_actual"), np.array([0, 1, 12]), 60)[:, 0]
    assert at.tolist() == [2 * 60, 26 * 60, 26 * 60]  # 00:00-01:00 Berlin is the end of the UTC day before


def _chain():
    return {
        "lag": LagTransformer(columns=["load_actual"], lags=[1], freq="day"),
        "profile": DailyProfileTransformer(columns="load_actual", freq="15min"),
        "hour stats": PeriodStatsTransformer(columns=["load_actual"]),
        "rolling stats": RollingStatsTransformer(column="load_actual", window_days=2, freq="15min"),
        "impute": ImputeTransformer(columns=["load_actual"]),
        "expression": LambdaTransformer(columns={"twice": "load_actual * 2"}),
        "sun": SolarGeometryTransformer(locations=[(52.0, 13.0)], freq="15min"),
        "normalise": DSTNormalizeTransformer(freq="15min"),
        "downsample": ResampleTransformer(freq="1h"),
    }


@pytest.mark.parametrize("name", list(_chain()))
def test_every_transformer_after_a_resample_keeps_the_record(name):
    frame = ResampleTransformer(freq="15min").transform(_hourly("2024-03-20", "2024-04-05"))
    record = native_periods_of(frame)["load_actual"]
    assert record and record[0].lengths == (60.0,)
    assert native_periods_of(_chain()[name].transform(frame))["load_actual"] == record


def test_daily_stats_keep_the_record():
    """On the hourly grid, which is DailyStatsTransformer's: a daily value spread over it."""
    days = pd.date_range("2024-01-01", periods=20, freq="D", tz=ZONE)
    frame = ResampleTransformer(freq="1h").transform(pd.DataFrame({"load_actual": np.arange(20.0)}, index=days))
    after = DailyStatsTransformer(columns=["load_actual"]).transform(frame)
    assert native_periods_of(after)["load_actual"][0].lengths == (1440.0,)


# ---------------------------------------------------------------------------
# Every route by which a frame reaches a model
# ---------------------------------------------------------------------------


class NewFrame(Transformer):
    """A user's transformer that builds its output from scratch, and so drops `attrs`."""

    def transform(self, df):
        return pd.DataFrame({name: df[name].to_numpy() for name in df.columns}, index=df.index)


def _csv(path, hourly):
    hourly.tz_convert("UTC").rename_axis("datetime").to_csv(path)
    return str(path)


def _data_pipeline(path, *more):
    return DataPipeline(
        sources=[CsvSource(path)],
        transformers=[
            TimezoneTransformer(ZONE),
            ResampleTransformer(freq="15min"),
            LambdaTransformer(columns={"one": "load_actual * 0 + 1"}),
            LagTransformer(columns=["one"], lags=[-1], freq="day"),
            *more,
        ],
    )


def _published_pipeline():
    info = InformationSet("11:45", ZONE, rules=STATIC)
    return ModelPipeline(information_set=info, availability="raise").add_model(_ols())


def _by_workflow(path, tmp_path):
    _data_pipeline(path).save(tmp_path / "data.yaml")
    _published_pipeline().save(tmp_path / "model.yaml")
    workflow = Workflow(
        "2024-01-01",
        "2024-02-15",
        ISSUE,
        ISSUE,
        data_pipeline=tmp_path / "data.yaml",
        model_pipeline=tmp_path / "model.yaml",
        data_cache=str(tmp_path / "cache"),
        model_target="load_actual",
        model_horizon=1,
        model_freq="15min",
    )
    workflow.save(tmp_path / "workflow.yaml")
    first = Workflow.load(tmp_path / "workflow.yaml").run()
    again = Workflow.load(tmp_path / "workflow.yaml").run()  # reads the cached data
    assert _predictions(first).equals(_predictions(again))
    return again


def _run_pipeline(path, **kwargs):
    return _data_pipeline(path, **kwargs).run("2024-01-01", "2024-02-15", cache=False)


def _by_the_frame_alone(path, tmp_path):
    return _quiet_run(_published_pipeline(), _run_pipeline(path))


def _by_source_rules_after_the_data_ran(path, tmp_path):
    data_pipeline = _data_pipeline(path)
    data = data_pipeline.run("2024-01-01", "2024-02-15", cache=False)
    pipeline = _published_pipeline()
    pipeline.information_set = pipeline.information_set.with_source_rules(
        [*data_pipeline.sources, *data_pipeline.transformers]
    )
    return _quiet_run(pipeline, _without_record(data))


def _by_a_custom_transformer(path, tmp_path):
    data = _data_pipeline(path, NewFrame()).run("2024-01-01", "2024-02-15", cache=False)
    return _quiet_run(_published_pipeline(), data)


def _by_a_reloaded_pipeline_and_information_set(path, tmp_path):
    _published_pipeline().save(tmp_path / "model.yaml")
    pipeline = ModelPipeline.load(tmp_path / "model.yaml")
    pipeline.information_set = InformationSet.from_dict(json.loads(json.dumps(pipeline.information_set.to_dict())))
    return _quiet_run(pipeline, _run_pipeline(path))


def _by_parquet(path, tmp_path):
    _run_pipeline(path).to_parquet(tmp_path / "frame.parquet")
    return _quiet_run(_published_pipeline(), pd.read_parquet(tmp_path / "frame.parquet"))


def _by_the_model_s_own_run(path, tmp_path):
    info = InformationSet("11:45", ZONE, rules=STATIC)
    ref = _ols().run(
        _run_pipeline(path), ISSUE, ISSUE, target="load_actual", horizon=1, freq="15min", information_set=info
    )
    return pd.DataFrame(ref._results)


def _by_a_live_forecast(path, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        issued = _published_pipeline().forecast(
            _run_pipeline(path), ISSUE, tmp_path / "live", target="load_actual", horizon=1, freq="15min"
        )
    return issued


ROUTES = {
    "a workflow's YAML": _by_workflow,
    "the frame alone": _by_the_frame_alone,
    "source rules after the data ran": _by_source_rules_after_the_data_ran,
    "a custom transformer": _by_a_custom_transformer,
    "a reloaded pipeline": _by_a_reloaded_pipeline_and_information_set,
    "a Parquet file": _by_parquet,
    "the model's own run": _by_the_model_s_own_run,
    "a live forecast": _by_a_live_forecast,
}


def _values(result):
    if hasattr(result, "predictions"):
        return _predictions(result)
    frame = result if isinstance(result, pd.DataFrame) else result.frame()
    return frame.set_index(["run_date", "hour"])["prediction"].sort_index()


@pytest.mark.parametrize("route", list(ROUTES))
def test_a_change_of_an_hourly_value_not_yet_known_moves_no_forecast(route, tmp_path):
    """End to end at `availability="raise"`, `newest_target="published"`: D's 10:00-11:00 hourly value is realised at 12:00,
    after the 11:45 issue. Read as quarter-hours, changing it moved the forecasts of periods 40-42 (10:00-10:30)."""
    hourly = _hourly()
    changed = hourly.copy()
    changed.loc[pd.Timestamp(f"{ISSUE} 10:00", tz=ZONE), "load_actual"] += 5000.0
    results = []
    for name, frame in (("base", hourly), ("changed", changed)):
        folder = tmp_path / name
        folder.mkdir()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.append(_values(ROUTES[route](_csv(folder / "load.csv", frame), folder)))
    assert len(results[0]) == 96
    assert _moved(*results) == []


def test_a_frame_that_lost_the_record_warns_and_reads_quarter_hours(tmp_path):
    """What can't be told is said: the same frame without `attrs`, the information set told nothing, moves periods 40-42 and
    warns of a column that repeats over whole hours."""
    results = []
    for shift in (0.0, 5000.0):
        hourly = _hourly()
        hourly.loc[pd.Timestamp(f"{ISSUE} 10:00", tz=ZONE), "load_actual"] += shift
        frame = _without_record(_with_one(ResampleTransformer(freq="15min").transform(hourly)))
        with pytest.warns(UserWarning, match=SPREAD):
            report = _published_pipeline().run(
                data=frame, test_start=ISSUE, test_end=ISSUE, target="load_actual", horizon=1, freq="15min"
            )
        results.append(_predictions(report))
    assert _moved(*results) == [40, 41, 42]


def test_a_live_frame_that_ends_mid_morning_is_judged_as_the_backtest_is():
    """At 11:45 the last hourly value published is 09:00-10:00, so a live frame's record ends there. What comes after is read
    as the hours before it: no quarter-hour of 10:00-11:00 trains the live fit that the backtest's doesn't train on."""
    whole = _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    known = _hourly()
    known.loc[known.index >= pd.Timestamp(f"{ISSUE} 10:00", tz=ZONE), "load_actual"] = np.nan
    live = _with_one(ResampleTransformer(freq="15min").transform(known))
    info = InformationSet("11:45", ZONE, rules=STATIC)
    day = pd.DatetimeIndex([ISSUE])
    newest = [
        info.for_frame(frame).newest_targets("load_actual", "15min", frame.index, day, horizon=1)
        for frame in (whole, live)
    ]
    assert np.array_equal(*newest) and set(newest[0][40:44, 0]) == {-1}
    assert _predictions(_quiet_run(_published_pipeline(), whole)).equals(
        _predictions(_quiet_run(_published_pipeline(), live))
    )


def test_a_live_directory_goes_on_when_the_periods_of_the_frame_change(tmp_path):
    """A live frame rolls on and has gaps, so the periods its values came from aren't compared: hourly history leaving a frame, or
    an hour missing from the feed, stops no day's forecast."""

    def live(day, first, missing=None, freq="15min"):
        hourly = _hourly()
        known = hourly[hourly.index < pd.Timestamp(f"{day} 10:00", tz=ZONE)]
        if missing is not None:
            known = known.drop(pd.Timestamp(f"{day} {missing}", tz=ZONE))
        fine = _quarters("2024-01-25", f"{day} 10:15")
        parts = [known[known.index < fine.index[0]], fine] if freq == "15min" else [known]
        frame = pd.concat(parts).loc[first:]
        whole = pd.date_range(frame.index[0], pd.Timestamp(day, tz=ZONE) + pd.Timedelta(days=2), freq=freq)
        frame = _with_one(ResampleTransformer(freq=freq).transform(frame).reindex(whole, copy=True))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline = ModelPipeline(information_set=InformationSet("11:45", ZONE, rules=STATIC)).add_model(_ols())
            result = pipeline.forecast(frame, day, str(tmp_path / freq), target="load_actual", horizon=1, freq=freq)
        return frame, result

    first, _ = live("2024-02-07", "2024-01-22")
    second, _ = live("2024-02-08", "2024-01-26")
    assert native_periods_of(first)["load_actual"] and not native_periods_of(second)["load_actual"]
    live("2024-02-07", "2024-01-22", freq="1h")
    live("2024-02-08", "2024-01-22", missing="08:00", freq="1h")


def test_each_pooled_zone_is_read_by_its_own_frame():
    """One zone's load is hourly and spread, the other's natively quarter-hourly: a change of D's 10:00-11:00 moves nothing in the
    first, and D's own 10:15 target still trains the second (realised at 11:30)."""

    def run(hourly, quarters, model):
        frames = {
            "DE": _with_one(ResampleTransformer(freq="15min").transform(hourly)),
            "AT": _with_one(ResampleTransformer(freq="15min").transform(quarters)),
        }
        info = InformationSet("11:45", ZONE, rules=STATIC)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            panel = (
                ModelPipeline(information_set=info, availability="raise")
                .add_model(model)
                .run(frames, test_start=ISSUE, test_end=ISSUE, target="load_actual", horizon=1, freq="15min")
            )
        return {zone: _predictions(report) for zone, report in panel.zones.items()}

    def changed(frame):
        frame = frame.copy()
        hour = frame.index.floor("1h") == pd.Timestamp(f"{ISSUE} 10:00", tz=ZONE)
        frame.loc[hour, "load_actual"] += 5000.0
        return frame

    plain = [run(h, _quarters(), _ols()) for h in (_hourly(), changed(_hourly()))]
    assert _moved(plain[0]["DE"], plain[1]["DE"]) == [] and _moved(plain[0]["AT"], plain[1]["AT"]) == []
    native = run(_hourly(), changed(_quarters()), _ols())
    assert _moved(plain[0]["AT"], native["AT"]) == [40, 41, 42]


def test_a_pooled_model_s_zones_are_checked_by_their_own_frames():
    """`load_actual_h-2` at 12:15 is late in the zone whose load is hourly and known in the one with quarter-hourly load."""

    def run(first, second):
        lag = LagTransformer(columns=["load_actual"], lags=[8], freq="15min").transform
        resample = ResampleTransformer(freq="15min").transform
        frames = {"DE": lag(_with_one(resample(first))), "AT": lag(_with_one(resample(second)))}
        model = OLSModel(_until_12_30, training_window=7, name="ols")
        pipeline = ModelPipeline(information_set=InformationSet("11:45", ZONE, rules=STATIC), availability="raise")
        return _quiet_run(pipeline.add_model(PooledModel(model)), frames)

    assert len(_predictions(run(_quarters(), _quarters(seed=3)).zones["DE"])) == 96
    for zone, frames in (("DE", (_hourly(), _quarters())), ("AT", (_quarters(), _hourly()))):
        with pytest.raises(InformationSetError, match=rf"zone '{zone}'(.|\n)*load_actual_h-2.*Periods 48-50"):
            run(*frames)


def test_ctx_and_known_only_read_the_hour():
    """A predictor function's `ctx.published`, at 12:15 for `load_actual_h-2` (10:15, of the hour that ends at 11:00), and a
    NaiveModel's `known_only`: no forecast from it on the quarter-hours of 12:00-12:45."""
    frame = LagTransformer(columns=["load_actual"], lags=[8], freq="15min").transform(
        _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    )

    def published(ctx):
        return ["load_actual_h-2"] if ctx.published("load_actual_h-2") else ["one_d+1"]

    info = InformationSet("11:45", ZONE, rules=STATIC)
    plan = OLSModel(published, training_window=7, name="ctx")._plan_predictors(
        frame, "load_actual", 1, "15min", info, ISSUE, ISSUE
    )
    reads = {period for period in range(96) if "load_actual_h-2" in plan.lists[plan.list_id_of(period, 1, ISSUE)]}
    assert reads == set(range(48))

    report = _quiet_run(
        ModelPipeline(information_set=info).add_model(NaiveModel(["load_actual_h-2"], name="naive")), frame
    )
    assert {hour for _, hour in _predictions(report).index} == set(range(48))


def test_a_plan_made_before_the_run_is_for_that_run():
    """`model.run(plan=...)` compares the plan's information set with the run's: each is told the frame's periods on its own."""

    def always(ctx):
        return ["one_d+1"]

    frame = _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    info = InformationSet("11:45", ZONE, rules=STATIC)
    model = OLSModel(always, training_window=7, name="ctx")
    model._set_freq("15min")
    plan = model._plan_predictors(frame, "load_actual", 1, "15min", info, ISSUE, ISSUE)
    run = dict(target="load_actual", horizon=1, freq="15min")
    assert model.run(frame, ISSUE, ISSUE, information_set=info, plan=plan, **run).count == 96
    with pytest.raises(ValueError, match="another information set"):
        model.run(frame, ISSUE, ISSUE, information_set=info.copy(), plan=plan, **run)


# ---------------------------------------------------------------------------
# What a resume compares, and `verify`
# ---------------------------------------------------------------------------


def test_a_resume_compares_the_period_of_the_target(tmp_path):
    """A store trained on quarter-hours read as such isn't continued by a run that reads the hours they came from:
    `native_periods` of the training cut. The same reading resumes."""
    frame = _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    save = {"save_dir": str(tmp_path)}
    _quiet_run(_published_pipeline(), _without_record(frame), **save)
    with pytest.raises(ManifestMismatchError, match="native_periods"):
        _quiet_run(_published_pipeline(), frame, **save)

    fresh = {"save_dir": str(tmp_path / "fresh")}
    first = _quiet_run(_published_pipeline(), frame, **fresh)
    assert _predictions(_quiet_run(_published_pipeline(), frame, **fresh)).equals(_predictions(first))
    cut = json.loads((tmp_path / "fresh" / "ols.manifest.json").read_text())["training_cut"]
    assert cut["native_periods"] == {"load_actual": [60.0]}
    with pytest.raises(ManifestMismatchError, match="native_periods"):
        _quiet_run(_published_pipeline(), _without_record(frame), **fresh)


def test_a_resume_compares_the_periods_known_only_reads(tmp_path):
    """Which forecasts a NaiveModel makes follows from its input's periods, so they are compared too."""
    frame = LagTransformer(columns=["load_actual"], lags=[8], freq="15min").transform(
        _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    )

    def pipeline():
        info = InformationSet("11:45", ZONE, rules=STATIC)
        return ModelPipeline(information_set=info).add_model(NaiveModel(["load_actual_h-2"], name="naive"))

    _quiet_run(pipeline(), frame, save_dir=str(tmp_path))
    _quiet_run(pipeline(), frame, save_dir=str(tmp_path))
    with pytest.raises(ManifestMismatchError, match="native_periods"):
        _quiet_run(pipeline(), _without_record(frame), save_dir=str(tmp_path))


def test_a_resume_compares_only_the_periods_that_decide(tmp_path):
    """The periods in the test period's data that are longer than a slot of the run's: an hourly model of a series that was spread and
    brought back resumes what an earlier version wrote, `x_d-1` is known whatever its period, and a frame that grew past the test
    period by hourly days resumes as it was."""
    back = ResampleTransformer(freq="1h").transform(ResampleTransformer(freq="15min").transform(_hourly()))
    frame = LagTransformer(columns=["load_actual"], lags=[1], freq="day").transform(_with_one(back))
    assert native_periods_of(frame)["load_actual"]
    spread = LagTransformer(columns=["load_actual"], lags=[1], freq="day").transform(
        _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    )
    grown = pd.concat([_quarters("2024-01-01", "2024-02-10"), _hourly("2024-02-10", "2024-02-15")])
    grown = _with_one(ResampleTransformer(freq="15min").transform(grown))
    before = _with_one(ResampleTransformer(freq="15min").transform(_quarters("2024-01-01", "2024-02-10")))
    assert native_periods_of(grown)["load_actual"] and not native_periods_of(before)["load_actual"]
    naive = NaiveModel(["load_actual_d-1"], name="ols")
    for number, (model, freq, stored, resumed) in enumerate(
        [
            (_ols(), "1h", _without_record(frame), frame),
            (naive, "15min", _without_record(spread), spread),
            (_ols(), "15min", before, grown),
        ]
    ):
        info = InformationSet("11:45", ZONE, rules=STATIC)
        save = {"save_dir": str(tmp_path / str(number)), "freq": freq}
        first = _quiet_run(ModelPipeline(information_set=info).add_model(model), stored, **save)
        again = _quiet_run(ModelPipeline(information_set=info).add_model(model), resumed, **save)
        assert _predictions(again).equals(_predictions(first))
        cut = json.loads((tmp_path / str(number) / "ols.manifest.json").read_text())["training_cut"]
        assert "native_periods" not in cut


@pytest.mark.parametrize("rebuilt", [False, True])
def test_verify_reads_the_hour_where_the_target_is_an_input_too(rebuilt):
    """`verify` trains on a copy of a target that is also an input, under another name: known when the target is. On the frame, and
    from the hourly source it rebuilds the frame from."""

    def build(hourly):
        frame = _with_one(ResampleTransformer(freq="15min").transform(hourly))
        return LagTransformer(columns=["load_actual"], lags=[1], freq="day").transform(frame)

    model = OLSModel(_own_value_until_10, training_window=7, newest_target="published", name="ols")
    info = InformationSet("11:45", ZONE, rules=STATIC)
    data = _hourly() if rebuilt else build(_hourly())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = (
            ModelPipeline(information_set=info)
            .add_model(model)
            .verify(
                data,
                "2024-02-05",
                ISSUE,
                target="load_actual",
                horizon=1,
                freq="15min",
                days=2,
                rebuild=build if rebuilt else None,
            )
        )
    assert set(report.table()["status"]) == {"ok"}


def test_verify_s_copy_of_the_target_is_known_when_the_target_is(monkeypatch):
    """The rule set `verify` probes with: its label holds the target's values, so it takes the target's periods with its rule."""
    from epftoolbox2 import verification

    seen = []
    probe = verification.leakage_probe

    def spy(model, data, run_day, information_set, target, **kwargs):
        if target != "load_actual":
            seen.append(information_set._resolve_for(target, 15).native)
        return probe(model, data, run_day, information_set, target, **kwargs)

    monkeypatch.setattr(verification, "leakage_probe", spy)
    frame = _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    frame = LagTransformer(columns=["load_actual"], lags=[1], freq="day").transform(frame)
    model = OLSModel(_own_value_until_10, training_window=7, newest_target="published", name="ols")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ModelPipeline(information_set=InformationSet("11:45", ZONE, rules=STATIC)).add_model(model).verify(
            frame, "2024-02-05", ISSUE, target="load_actual", horizon=1, freq="15min", days=1
        )
    assert seen and all(record[0][0].lengths == (60.0,) for record in seen)


def test_explain_shows_when_the_hour_is_known():
    """`explain` of the forecast of 12:15: its input's time of day and its newest target are the hour's."""
    frame = LagTransformer(columns=["load_actual"], lags=[8], freq="15min").transform(
        _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    )
    info = InformationSet("11:45", ZONE, rules=STATIC)
    tables = (
        ModelPipeline(information_set=info)
        .add_model(_ols(predictors=["load_actual_h-2", "one_d+1"]))
        .explain(frame, "ols", horizon=1, hour=49, target="load_actual", freq="15min", test=(ISSUE, ISSUE), echo=False)
    )
    row = tables["predictors"].set_index("predictor").loc["load_actual_h-2"]
    assert (row["known"], row["status"]) == ("D 12:00", "late")


def test_a_late_predictor_is_refused_before_any_fit():
    frame = LagTransformer(columns=["load_actual"], lags=[8], freq="15min").transform(
        _with_one(ResampleTransformer(freq="15min").transform(_hourly()))
    )
    info = InformationSet("11:45", ZONE, rules=STATIC)
    model = OLSModel(_until_12_30, training_window=7, name="m")
    with pytest.raises(InformationSetError, match=r"load_actual_h-2.*Periods 48-50"):
        ModelPipeline(information_set=info, availability="raise").add_model(model).run(
            data=frame, test_start=ISSUE, test_end=ISSUE, target="load_actual", horizon=1, freq="15min"
        )


# ---------------------------------------------------------------------------
# What can't be told, and the record itself
# ---------------------------------------------------------------------------


def test_a_told_transformer_that_built_no_frame_warns():
    """The record is the last `transform`'s: a fresh instance told in place of the one that ran records nothing, and says so,
    unless the frame itself does."""
    quarter = ResampleTransformer(freq="15min").transform(_hourly("2024-02-01", "2024-02-12"))
    told = InformationSet("11:45", ZONE).with_source_rules([ResampleTransformer(freq="15min")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _late(told.for_frame(quarter), ["load_actual"], "15min", quarter.index, "2024-02-05", "2024-02-06", 96)
    with pytest.warns(UserWarning, match="hasn't transformed a frame"):
        _late(told, ["load_actual"], "15min", quarter.index, "2024-02-05", "2024-02-06", 96)


def _solar(day_hours):
    """Hourly output that is zero but for `day_hours` hours around noon: a December or a June day."""
    hourly = _hourly()
    hour = hourly.index.hour
    first = 12 - day_hours // 2
    hourly.loc[(hour < first) | (hour >= first + day_hours), "load_actual"] = 0.0
    return hourly


def test_an_untold_spread_realised_column_warns_where_it_can_matter():
    """Without a record, a model reading a realised column whose quarter-hours repeat each hour is warned (a predictor at lag 0 or
    in hours, or the target of `newest_target="published"`), solar output in December and a column left empty between the
    hours (`fill=None`) among them; `x_d-1`, known whatever its period, a constant and native quarter-hourly data aren't."""

    def warned(frame, predictors, newest_target):
        frame = LagTransformer(columns=["load_actual"], lags=[1], freq="day").transform(_with_one(frame))
        info = InformationSet("11:45", ZONE, rules=STATIC)
        pipeline = ModelPipeline(information_set=info, availability="warn")
        pipeline.add_model(_ols(newest_target, ["one_d+1", *predictors], name="m"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.run(data=frame, test_start=ISSUE, test_end=ISSUE, target="load_actual", horizon=1, freq="15min")
        return len([w for w in caught if SPREAD in str(w.message)])

    recorded = ResampleTransformer(freq="15min").transform(_hourly())
    spread = _without_record(recorded)
    assert warned(spread, [], "published") == 1
    assert warned(spread, ["load_actual"], "d-1") == 1
    assert warned(spread, ["load_actual_d-1"], "d-1") == 0
    assert warned(_quarters(), ["load_actual"], "published") == 0
    assert warned(recorded, ["load_actual"], "published") == 0
    resample = ResampleTransformer(freq="15min").transform
    assert warned(_without_record(resample(_solar(8))), ["load_actual"], "d-1") == 1
    assert warned(_without_record(resample(_solar(0))), ["load_actual"], "d-1") == 0


@pytest.mark.parametrize(
    "name, known",
    [("load_actual_h-24", True), ("load_actual_h-12", False), ("load_actual_d-1", True), ("load_actual", False)],
)
def test_a_value_known_whatever_its_period_is_no_reason_to_warn(name, known):
    from epftoolbox2.models._contract import known_whatever_the_period

    info = InformationSet("11:45", ZONE)
    assert known_whatever_the_period(name, info, 15, 60.0) is known
    slow = InformationSet("11:45", ZONE, rules={"load_actual": Availability.realised("12h")})
    assert known_whatever_the_period(name, slow, 15, 60.0) is False


def test_a_spread_column_read_through_ctx_alone_warns():
    def asks(ctx):
        return ["one_d+1"] if ctx.published("load_actual") else ["one_d+1", "other_d+1"]

    frame = ResampleTransformer(freq="15min").transform(_hourly()).assign(other=2.0, price=_quarters()["load_actual"])
    frame = LagTransformer(columns=["other"], lags=[-1], freq="day").transform(_with_one(frame))
    info = InformationSet("11:45", ZONE, rules={**STATIC, "other": Availability.static()})
    pipeline = ModelPipeline(information_set=info).add_model(OLSModel(asks, training_window=7, name="m"))
    run = dict(test_start=ISSUE, test_end=ISSUE, target="price", horizon=1, freq="15min")
    with pytest.warns(UserWarning, match=SPREAD):
        pipeline.run(data=_without_record(frame), **run)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=f".*{SPREAD}")
        pipeline.run(data=frame, **run)


@pytest.mark.parametrize("past, target, warns", [(("load_actual",), "price", True), ((), "load_actual", False)])
def test_a_spread_series_of_a_foundation_model_warns(past, target, warns):
    """A past series reads D's own values as far as its rule calls them known; the target's context ends at D-1 by default."""
    from tests.models.test_foundation import FakeFM

    frame = ResampleTransformer(freq="15min").transform(_hourly()).assign(price=_quarters()["load_actual"])
    model = FakeFM(known_ahead=(), past=past, context=3, name="fm", newest_target="published" if past else "d-1")
    pipeline = ModelPipeline(information_set=InformationSet("11:45", ZONE), availability="warn").add_model(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.run(
            data=_without_record(frame), test_start=ISSUE, test_end=ISSUE, target=target, horizon=1, freq="15min"
        )
    assert any(SPREAD in str(one.message) for one in caught) is warns


def test_a_column_empty_between_its_hours_is_seen_as_hourly():
    from epftoolbox2.models._contract import _step_filled

    empty = ResampleTransformer(freq="15min", fill=None).transform(_hourly())
    assert _step_filled(empty, "load_actual", (60, 30), 15) == 60
    assert native_periods_of(empty)["load_actual"][0].lengths == (60.0,)
    half = ResampleTransformer(freq="15min").transform(_quarters().resample("30min").mean())
    assert _step_filled(half, "load_actual", (60, 30), 15) == 30
    assert _step_filled(_quarters(), "load_actual", (60, 30), 15) is None
    microseconds = empty.set_axis(empty.index.as_unit("us"))
    assert _step_filled(microseconds, "load_actual", (60, 30), 15) == 60


def test_the_record_follows_each_value_s_own_period():
    """Nothing before a transform, `()` for a column no slot of which holds a longer period, and for one whose periods straddle the
    output's bins (hourly values starting at :30, resampled to whole hours) each bin is known when the later of its halves is."""
    resampler = ResampleTransformer(freq="1h")
    assert resampler._native is None
    starts = pd.date_range("2024-01-01 00:30", periods=48, freq="1h", tz="UTC")
    frame = resampler.transform(pd.DataFrame({"x": np.arange(48.0)}, index=starts))
    (record,) = resampler._native["x"]
    assert native_periods_of(frame) == resampler._native
    assert len(record.runs) == 1 and record.lengths == (60.0,)
    epoch = pd.Timestamp("2024-01-01 02:00", tz="UTC").value // 60_000_000_000
    # The bin 01:00-02:00 holds the values of 00:30-01:30 and 01:30-02:30: known when 02:30 is.
    assert record.end_of(np.array([float(epoch)]))[0] == epoch + 30
    assert frame.index[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    naive = pd.date_range("2024-01-01", periods=96, freq="15min")
    assert native_periods_of(ResampleTransformer(freq="15min").transform(pd.DataFrame({"x": 1.0}, index=naive))) == {
        "x": ()
    }


def test_a_value_spread_twice_covers_the_longest_of_its_periods():
    """Daily to hourly to quarter-hourly: 10:15 holds the day's value, known an hour after midnight."""
    days = pd.date_range("2024-01-01", periods=30, freq="D", tz=ZONE)
    frame = pd.DataFrame({"load_actual": np.arange(30.0)}, index=days)
    for freq in ("1h", "15min"):
        frame = ResampleTransformer(freq=freq).transform(frame)
    assert [one.lengths for one in native_periods_of(frame)["load_actual"]] == [(1440.0,), (60.0,)]
    info = InformationSet("11:45", ZONE).for_frame(frame)
    clock = info._issue_clock(pd.DatetimeIndex(["2024-01-15"]), frame.index, "15min")
    assert clock.available(info._resolve_for("load_actual", 15), np.array([41]), 15)[0, 0] == 25 * 60


def test_the_record_is_text_that_survives_pandas():
    """One JSON string: kept by copies, slices, Parquet and a `concat` of frames that agree, dropped by one of frames that don't."""
    frame = ResampleTransformer(freq="15min").transform(_hourly("2024-02-01", "2024-02-05"))
    assert isinstance(frame.attrs[NATIVE_PERIODS_ATTR], str)
    record = native_periods_of(frame)
    assert native_periods_of(frame.loc["2024-02-02":].copy()) == record
    halves = ResampleTransformer(freq="15min").transform(_hourly("2024-02-05", "2024-02-08"))
    assert native_periods_of(pd.concat([frame, halves])) == record  # hourly all along: the same record for any span
    assert native_periods_of(pd.concat([frame, _quarters("2024-02-05", "2024-02-08")])) == {}
