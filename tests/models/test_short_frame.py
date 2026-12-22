"""A frame that starts too late for a training window is refused, with or without `refit`: `_check_reaches_back` for
`refit=None` (tests/models/test_refit.py and test_refit_auto.py hold the refit models' cases).

A model given `training_window=W` used to train on however many of the W days the frame had, without a word, so models given
different windows could be the same model. Each case here asks for the exact day: a frame from it gives the long frame's
forecasts to the bit, one from the day after is refused naming it, and with the check off that one's forecasts move.
"""

import json
import warnings
from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.transformers import (
    DailyProfileTransformer,
    DailyStatsTransformer,
    LagTransformer,
    RollingStatsTransformer,
)
from epftoolbox2.information_set import Availability, InformationSet
from epftoolbox2.models import LEARModel, NaiveModel, OLSModel
from epftoolbox2.models._worker import _worker_init
from epftoolbox2.models.base import BaseModel, _FrameHead
from epftoolbox2.pipelines import ModelPipeline
from tests.synthetic import PREDICTORS, calendar_shift, make_market_data

TEST = ("2023-03-24", "2023-03-28")  # over the spring switch
ZONE = "Europe/Warsaw"
RULES = {
    "load": Availability.published("10:00", 7),
    "wind": Availability.published("10:00", 7),
    "is_weekend": Availability.static(),
    "is_weekday": Availability.static(),
}


class InProcessPool:
    """Stands in for the worker pool, whose start is most of the time these runs would take."""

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


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")
    monkeypatch.setattr("epftoolbox2.models.base.ProcessPoolExecutor", InProcessPool)


@pytest.fixture(scope="module")
def market():
    return make_market_data(start="2022-12-01", days=130, horizon=2, noise=5.0, seed=3)


def shift(day, days):
    return (pd.Timestamp(day) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")


def cut(data, first):
    """`data` from the local date `first` on: its lags, built before, stay."""
    return data[data.index.tz_localize(None).normalize() >= pd.Timestamp(first)]


# Predictors whose last suffix alone doesn't say how far back they look: what builds them, and the days they look back.
WEEK_LAG = LagTransformer("price", 7, "day")
NESTED = {
    "price_d-7_day_mean": ([WEEK_LAG, DailyStatsTransformer("price_d-7", ["mean"])], 7),
    "price_d-7_h05": ([WEEK_LAG, DailyProfileTransformer("price_d-7")], 7),
    "price_d-7_roll7max_d-1": ([WEEK_LAG, RollingStatsTransformer("price_d-7", 7, "max", 1)], 14),
    "wind_d+1_d-1": ([LagTransformer("wind_d+1", 1, "day")], 1),
    "wind_d+1_d-7": ([LagTransformer("wind_d+1", 7, "day")], 7),
    "wind_d+1_h-24": ([LagTransformer("wind_d+1", 24, "hour")], 1),
    "wind_d+1_h-1": ([LagTransformer("wind_d+1", 1, "hour")], 1),
    "load_d+{horizon}_h-1": ([LagTransformer(["load_d+1", "load_d+2"], 1, "hour")], 1),
}


def built_from(data, first, name=None):
    """The frame as a pipeline fetching from `first` builds it: no `price_d-1` on its first date, and with `name` that column of
    `NESTED`, empty for as long as it looks back."""
    out = cut(data, first).copy()
    out["price_d-1"] = calendar_shift(out["price"], -1)
    for step in NESTED[name][0] if name is not None else ():
        out = step.transform(out)
    return out


def keyed(records):
    return {
        (r["run_date"], r["hour"], r["horizon"]): json.dumps(r, sort_keys=True) for r in records if r["status"] == "ok"
    }


def check_off(monkeypatch):
    monkeypatch.setattr(BaseModel, "_check_reaches_back", lambda self, *args: None)


def lagged_on_weekdays(ctx):
    return [*PREDICTORS, "price_d-1"] if ctx.issue_day.weekday() < 5 else list(PREDICTORS)


# -- the day asked for -----------------------------------------------------------------------------------------------------


def test_a_frame_shorter_than_the_window_is_refused_naming_the_day():
    """Issued 1 March, horizon 1: 90 rows up to 27 February start on 30 November, whose price_d-1 is the 29th's."""
    data = make_market_data(start="2023-01-01", days=110, horizon=1)
    model = OLSModel(PREDICTORS + ["price_d-1"], training_window=90)
    with pytest.raises(ValueError) as refused:
        model.run(data, "2023-03-01", "2023-03-05", horizon=1)
    message = str(refused.value)
    assert (
        "with training_window=90 the forecast issued on 2023-03-01 at horizon 1 trains on rows from 2022-11-30"
        in message
    )
    assert "its price_d-1 reads 1 day before that, but the frame starts on 2023-01-01" in message
    assert "Start the frame on 2022-11-29 or earlier, issue the first forecast at least 33 days later" in message
    assert "at most 57 days or training_window='expanding'" in message
    # each way out it names works, to the day
    OLSModel(PREDICTORS + ["price_d-1"], training_window=57).run(data, "2023-03-01", "2023-03-01", horizon=1)
    OLSModel(PREDICTORS + ["price_d-1"], training_window="expanding").run(data, "2023-03-01", "2023-03-01", horizon=1)
    model.run(data, "2023-04-03", "2023-04-03", horizon=1)
    for window, day in ((58, "2023-03-01"), (90, "2023-04-02")):
        with pytest.raises(ValueError, match="Start the frame on 2022-12-31 or earlier"):
            OLSModel(PREDICTORS + ["price_d-1"], training_window=window).run(data, day, day, horizon=1)


# (predictors, needed: the first issue day - window - 2 (the deepest horizon) - the lag, run's keywords, training window)
CASES = {
    "no-lag": (PREDICTORS, "2023-02-02", {}, 48),
    "lag": ([*PREDICTORS, "price_d-1"], "2023-02-01", {}, 48),
    "function": (lagged_on_weekdays, "2023-02-01", {"information_set": InformationSet("11:45", ZONE, rules=RULES)}, 48),
    "windows": (PREDICTORS, "2023-02-02", {}, [14, 48]),
    "windows-expanding": (PREDICTORS, "2023-02-02", {}, [48, "expanding"]),
    "sundays": (PREDICTORS, "2023-02-04", {"issue_days": ["sunday"]}, 48),  # the 26th is the first issue day
    **{name: ([*PREDICTORS, name], shift("2023-02-02", -days), {}, 48) for name, (_, days) in NESTED.items()},
}


@pytest.mark.parametrize(("predictors", "needed", "kwargs", "window"), CASES.values(), ids=CASES)
def test_the_day_asked_for_is_exact(market, monkeypatch, predictors, needed, kwargs, window):
    nested = predictors[-1] if isinstance(predictors, list) and predictors[-1] in NESTED else None

    def run(first):
        frame = built_from(market, first, nested)
        return keyed(OLSModel(predictors, training_window=window).run(frame, *TEST, horizon=2, **kwargs)._results)

    long = run("2022-12-01")
    if window == [48, "expanding"]:  # the expanding member's forecasts follow the frame's start, the other's don't
        assert run(needed)
    else:
        assert run(needed) == long
    with pytest.raises(ValueError, match=f"Start the frame on {needed} or earlier"):
        run(shift(needed, 1))
    check_off(monkeypatch)
    assert run(shift(needed, 1)) != long


def test_the_first_validation_forecast_counts(market):
    """The validation window comes first, so it decides; the message says which forecast it is."""
    pipeline = ModelPipeline().add_model(OLSModel(PREDICTORS, training_window=30, name="m"))
    windows = {"validation": ("2023-03-01", "2023-03-03"), "test": ("2023-03-24", "2023-03-25"), "horizon": 1}
    pipeline.run(cut(market, "2023-01-29"), **windows)
    with pytest.raises(
        ValueError, match="the validation forecast issued on 2023-03-01 .* Start the frame on 2023-01-29"
    ):
        pipeline.run(cut(market, "2023-01-30"), **windows)
    pipeline.run(cut(market, "2023-01-30"), test=windows["test"], horizon=1)


def test_published_targets_end_later_and_need_less(market):
    """`newest_target="published"` with D's price out the day before: the rows end at D-h, one day later than under "d-1"."""
    info = InformationSet("11:45", ZONE, rules={**RULES, "price": Availability.published("13:00", 1)})

    def run(frame, newest):
        model = OLSModel(PREDICTORS, training_window=48, newest_target=newest)
        return model.run(frame, *TEST, horizon=2, information_set=info)

    for newest, needed in (("d-1", "2023-02-02"), ("published", "2023-02-03")):
        run(cut(market, needed), newest)
        with pytest.raises(ValueError, match=f"Start the frame on {needed} or earlier"):
            run(cut(market, shift(needed, 1)), newest)


def test_the_lag_of_each_horizon_s_own_list_counts(market):
    """The day lag is on horizon 1's list alone, whose rows start a day after horizon 2's: both need 2 February."""

    def predictors(horizon):
        return [f"load_d+{horizon}", *(["price_d-1"] if horizon == 1 else [])]

    def run(frame):
        return keyed(OLSModel([predictors_of], training_window=48).run(frame, *TEST, horizon=2)._results)

    def predictors_of(horizon):
        return "price_d-1" if horizon == 1 else "wind_d+2"

    assert run(built_from(market, "2023-02-02")) == run(market)
    with pytest.raises(ValueError, match="Start the frame on 2023-02-02 or earlier"):
        run(built_from(market, "2023-02-03"))


def test_lear_s_default_windows_need_two_years():
    """LEAR's default holds a 728-day window: on a year of data that member used to be a second expanding one."""
    data = make_market_data(start="2022-01-01", days=460, horizon=1, noise=5.0, seed=3)
    with pytest.raises(ValueError, match="its 728-day training window .* Start the frame on 2021-03-03 or earlier"):
        LEARModel(PREDICTORS).run(data, "2023-03-02", "2023-03-02", horizon=1)
    LEARModel(PREDICTORS, training_window=[56, 84, "expanding"]).run(data, "2023-03-02", "2023-03-02", horizon=1)


# -- lags the frame holds --------------------------------------------------------------------------------------------------


def test_a_lag_built_before_the_frame_was_cut_asks_for_nothing(market):
    """A frame prepared with its lags and then cut (or `dropna()`ed, or read from a file) has them on every row: 48 whole
    training rows are there from 2 February on, so nothing is short. A day later a row is missing and it is refused, the day
    named counting the lag, which a frame built from it needs. The same with `refit`."""
    for refit, needed in (
        (None, "2023-02-02"),
        ("7D", "2023-01-29"),
    ):  # the 24th, a Friday, is fitted on Monday the 20th

        def run(frame):
            model = OLSModel([*PREDICTORS, "price_d-1"], training_window=48, refit=refit)
            return keyed(model.run(frame, *TEST, horizon=2)._results)

        assert run(cut(market, needed)) == run(market)
        with pytest.raises(ValueError, match=f"Start the frame on {shift(needed, -1)} or earlier"):
            run(built_from(market, needed))
        with pytest.raises(ValueError, match=f"Start the frame on {shift(needed, -1)} or earlier"):
            run(cut(market, shift(needed, 1)))


def starts_empty(frame, name):
    """How many of the frame's first whole dates have no value of `name` in some period."""
    head = _FrameHead(frame, "1h")
    return head.holds_from([name]) - head.whole.toordinal()


@pytest.mark.parametrize("start", ["2023-03-24", "2023-03-25", "2023-03-26", "2023-10-26", "2023-10-29"])
def test_where_a_lag_s_values_start(start):
    """A lag built from the frame is empty for as long as it looks back, over a 23- and a 25-hour day too (an hour lag counts
    elapsed hours); one built before the frame was cut is there, or, cut by fewer days than it looks back, is empty for less."""
    long = make_market_data(start=shift(start, -20), days=60, horizon=1)

    def lagged(frame):
        hours = {f"load_h-{n}": frame["load"].shift(n) for n in (3, 72, 168)}
        return frame.assign(**{f"price_d-{n}": calendar_shift(frame["price"], -n) for n in (1, 7)}, **hours)

    built, held = lagged(cut(long, start)), cut(lagged(long), start)
    spring = pd.Timestamp("2023-03-26")
    for name, days in {"price_d-1": 1, "price_d-7": 7, "load_h-3": 1, "load_h-72": 3, "load_h-168": 7}.items():
        # 72 elapsed hours before midnight, across the 23-hour day, are in the date before the one three days back
        days += name in ("load_h-72", "load_h-168") and pd.Timestamp(start) <= spring < pd.Timestamp(shift(start, days))
        assert (starts_empty(built, name), starts_empty(held, name)) == (days, 0), name
        assert starts_empty(cut(built, shift(start, 1)), name) == days - 1, name
    assert starts_empty(built, "load_d+1") == 0
    assert starts_empty(built, "missing_d-2") == 2  # no such column: refused by name later on
    late = built.assign(**{"price_d-1": built["price_d-1"].where(built.index >= built.index[24 * 9])})
    assert starts_empty(late, "price_d-1") == 1  # short of its own data, which an earlier frame wouldn't give


@pytest.mark.parametrize("name", ["load_h-72", "load_min-4320"])
def test_an_hour_or_minute_lag_over_the_spring_switch_names_a_day_that_works(monkeypatch, name):
    """Midnight of 28 March reads the load 72 elapsed hours before at 23:00 on the 24th: a frame from the 25th, three dates before,
    isn't enough, and one from any later day is told the 24th at once."""
    frame = make_market_data(start="2023-03-01", days=60, horizon=1, noise=5.0)

    def run(first):
        data = cut(frame, first)
        model = OLSModel([*PREDICTORS, name], training_window=20)  # rows from 28 March for an issue on 18 April
        ref = model.run(data.assign(**{name: data["load"].shift(72)}), "2023-04-18", "2023-04-18", horizon=1)
        return keyed(ref._results)

    for first in ("2023-03-25", "2023-03-26", "2023-03-27", "2023-03-30"):
        with pytest.raises(ValueError, match="rows from 2023-03-28.*Start the frame on 2023-03-24 or earlier"):
            run(first)
    assert run("2023-03-24") == run("2023-03-01")
    check_off(monkeypatch)
    assert run("2023-03-25") != run("2023-03-01")


def test_an_hour_lag_of_a_naive_forecast_over_the_spring_switch_names_a_day_that_works():
    """A model that fits nothing asks for the issue day's own row, whose midnight reads `price_h-24` two dates back."""
    frame = make_market_data(start="2023-03-01", days=40, horizon=1)

    def run(first):
        data = cut(frame, first)
        data = data.assign(**{"price_h-24": data["price"].shift(24)})
        return NaiveModel(["price_h-24"]).run(data, "2023-03-27", "2023-03-29", horizon=1)

    with pytest.raises(
        ValueError, match="issued on 2023-03-27, but the frame starts on 2023-03-28.*on 2023-03-25 or ear"
    ):
        run("2023-03-28")
    assert run("2023-03-25").produced == 3 * 24


@pytest.mark.parametrize("refit", [None, "7D"])
def test_a_lag_cut_by_less_than_it_looks_back_still_counts(market, monkeypatch, refit):
    """`price_d-1` and `price_d-7` built on a frame whose first day is then dropped, as `dropna(subset=["price_d-1"])` does: the
    week's lag is still empty for 6 days, whose rows don't train."""
    model = OLSModel([*PREDICTORS, "price_d-1", "price_d-7"], training_window=30, refit=refit)
    first = "2023-02-20" if refit is None else "2023-02-16"  # the earliest row: 24 March - 30 - 2, or Monday the 20th's

    def dropped(day):
        frame = built_from(market, day)
        frame["price_d-7"] = calendar_shift(frame["price"], -7)
        return cut(frame, shift(day, 1))

    def run(frame):
        return keyed(model.run(frame, *TEST, horizon=2)._results)

    long = run(market.assign(**{"price_d-7": calendar_shift(market["price"], -7)}))
    assert run(dropped(shift(first, -7))) == long
    with pytest.raises(ValueError, match=f"Start the frame on {shift(first, -7)} or earlier"):
        run(dropped(shift(first, -6)))
    check_off(monkeypatch)
    assert run(dropped(shift(first, -6))) != long


def test_a_rolling_statistic_reads_its_whole_window(market, monkeypatch):
    """`price_roll7mean_d-1` is a mean of the 7 days ending the day before, so it reads 7 days back, not one; one that takes fewer
    days (`min_days`) has its values sooner and asks for no more than that."""

    def frame(day, min_days=None):
        rolling = RollingStatsTransformer("price", window_days=7, stat="mean", lag_days=1, min_days=min_days)
        return rolling.transform(cut(market, day))

    def run(data):
        model = OLSModel([*PREDICTORS, "price_roll7mean_d-1"], training_window=30)
        return model.run(data, "2023-03-22", "2023-03-23", horizon=1)  # rows from 19 February on

    run(frame("2023-02-12"))
    with pytest.raises(
        ValueError, match="roll7mean_d-1 reads 7 days before that.*Start the frame on 2023-02-12 or earl"
    ):
        run(frame("2023-02-13"))
    run(frame("2023-02-16", min_days=3))
    with pytest.raises(ValueError, match="at least 1 day later, or give a training window of at most 29 days"):
        run(frame("2023-02-17", min_days=3))


def test_a_first_date_that_starts_late_isn_t_whole(market):
    """A frame from UTC midnight starts at 01:00 in Warsaw, so midnight's fits have no row on its first date."""
    model = OLSModel(PREDICTORS, training_window=48)
    whole = cut(market, "2023-02-02")
    model.run(whole, *TEST, horizon=2)
    with pytest.raises(
        ValueError, match="2023-02-02 at 01:00, so its first whole day is 2023-02-03.*frame on 2023-02-02"
    ):
        model.run(whole.iloc[1:], *TEST, horizon=2)
    daytime = cut(market, "2023-02-02")
    daytime = daytime[(daytime.index.hour >= 8) & (daytime.index.hour < 20)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert model.run(daytime, *TEST, horizon=2).produced == 5 * 2 * 12  # a frame of days from 08:00 on is whole


def test_a_date_whose_clock_skips_midnight_is_whole_from_its_first_hour(monkeypatch):
    """Santiago's clock goes from midnight to 01:00 on 3 September 2023: a frame from that date has every row it has."""
    market = make_market_data(start="2023-08-01", days=60, tz="America/Santiago", horizon=1, noise=5.0)

    def run(first):
        model = OLSModel([*PREDICTORS, "price_d-1"], training_window=10)
        return keyed(model.run(built_from(market, first), "2023-09-15", "2023-09-15", horizon=1)._results)

    assert built_from(market, "2023-09-03").index[0].hour == 1
    assert run("2023-09-03") == run("2023-08-01")  # rows from the 4th, whose price_d-1 is the 3rd's
    with pytest.raises(ValueError, match="Start the frame on 2023-09-03 or earlier"):
        run("2023-09-04")
    check_off(monkeypatch)
    assert run("2023-09-04") != run("2023-08-01")


def test_a_function_s_list_counts_on_its_own_days(market):
    """The first day's list has no lag, the later days' has: only theirs is asked for, a day later and a day further back."""

    def later(ctx):
        return [*PREDICTORS, "price_d-1"] if ctx.issue_day.isoformat() > TEST[0] else list(PREDICTORS)

    def run(frame):
        model = OLSModel(later, training_window=48)
        return keyed(
            model.run(frame, *TEST, horizon=2, information_set=InformationSet("11:45", ZONE, rules=RULES))._results
        )

    assert run(built_from(market, "2023-02-02")) == run(market)
    with pytest.raises(ValueError, match="Start the frame on 2023-02-02 or earlier"):
        run(built_from(market, "2023-02-03"))


def test_the_ways_out_of_a_refit_model_s_refusal(market):
    """A later test moves a refit day, except with `refit="once"`; with a validation window it is that one that must move."""
    short = cut(market, "2023-02-10")
    once = OLSModel(PREDICTORS, training_window=30, refit="once", refit_from="2023-03-06")
    with pytest.raises(ValueError, match="or earlier, or give a later refit_from.$"):
        once.run(short, *TEST, horizon=1)
    weekly = OLSModel(PREDICTORS, training_window=30, refit="7D", name="m")
    with pytest.raises(ValueError, match="or earlier, or the validation later.$"):
        ModelPipeline().add_model(weekly).run(short, validation=("2023-03-06", "2023-03-08"), test=TEST, horizon=1)
    with pytest.raises(ValueError, match="or earlier, or the test later.$"):
        weekly.run(short, "2023-03-06", "2023-03-08", horizon=1)


# -- what isn't refused ----------------------------------------------------------------------------------------------------


def test_a_young_market_forecasts_with_an_expanding_window(market):
    """60 days of data and a live forecast: a 365-day window is refused, saying what to give; `"expanding"` trains on all of it."""
    young = built_from(market, "2023-01-25")
    kwargs = {"horizon": 2, "forecast_only": True}
    with pytest.raises(ValueError, match="or give a training window of at most 53 days or training_window='expanding'"):
        OLSModel([*PREDICTORS, "price_d-1"], training_window=365).run(young, "2023-03-22", "2023-03-22", **kwargs)
    for window in (53, "expanding"):
        ref = OLSModel([*PREDICTORS, "price_d-1"], training_window=window).run(
            young, "2023-03-22", "2023-03-22", **kwargs
        )
        assert ref.produced == 48


def test_windows_without_a_length_need_the_issue_day_s_own_rows(market):
    """Naive fits nothing and an expanding window trains on what there is: they are refused only for a day the frame doesn't have."""
    frame = built_from(market, "2023-03-20")
    naive = NaiveModel(["price_d-1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        naive.run(frame, "2023-03-20", "2023-03-22", horizon=1)
        OLSModel(["load_d+{horizon}"], training_window="expanding").run(frame, "2023-03-20", "2023-03-24", horizon=1)
    with pytest.raises(
        ValueError, match="issued on 2023-03-19, but the frame starts on 2023-03-20.*on 2023-03-18 or ear"
    ):
        naive.run(frame, "2023-03-19", "2023-03-22", horizon=1)
    with pytest.raises(
        ValueError, match="issued on 2023-03-19, but the frame starts on 2023-03-20.*on 2023-03-17 or ear"
    ):
        OLSModel(["load_d+{horizon}"], training_window="expanding").run(frame, "2023-03-19", "2023-03-24", horizon=1)


def test_a_window_no_row_of_which_is_there_is_offered_no_shorter_one(market):
    with pytest.raises(
        ValueError, match="on 2023-02-26 or earlier, or issue the first forecast at least 28 days later.$"
    ):
        OLSModel(PREDICTORS, training_window=20).run(cut(market, "2023-03-26"), "2023-03-20", "2023-03-27", horizon=2)


def test_the_window_s_rows_are_all_there(market):
    """What the check stands for: at the day it asks for, every fit has its `training_window` rows."""
    model = OLSModel([*PREDICTORS, "price_d-1"], training_window=48)
    counts = []
    original = OLSModel._fit_predict

    def counted(self, train_x, train_y, test_x):
        counts.append(len(train_y))
        return original(self, train_x, train_y, test_x)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(OLSModel, "_fit_predict", counted)
        model.run(built_from(market, "2023-01-28"), "2023-03-20", "2023-03-21", horizon=2)
    assert len(counts) == 2 * 2 * 24 and np.unique(counts).tolist() == [48]
