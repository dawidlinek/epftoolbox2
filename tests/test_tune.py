"""`tune.BayesSearch`: proposals and successive halving on the validation period alone, returning ordinary models.

The tests that count promotions or share a journal between processes score trials with a cheap stand-in for the model run
(`_score`): they test the search, not a model. The others run OLS (a window and a subset of predictors), and a torch model
where torch is installed.
"""

import json
import math
import os
import subprocess
import sys
import textwrap
import warnings
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from threadpoolctl import threadpool_limits

from epftoolbox2 import cli
from epftoolbox2._extras import MissingExtraError
from epftoolbox2.data.transformers import ImputeTransformer
from epftoolbox2.evaluators import MAEEvaluator
from epftoolbox2.information_set import Availability, InformationSet
from epftoolbox2.models import OLSModel
from epftoolbox2.models._calendar import IssueCalendar
from epftoolbox2.models._worker import _worker_init
from epftoolbox2.pipelines import ModelPipeline, Workflow
from epftoolbox2.results.manifest import manifest_path
from epftoolbox2.tune import BayesSearch, SearchResult, Subset
from epftoolbox2.tune import bayes
from tests.synthetic import PREDICTORS, calendar_shift, make_market_data

ROOT = Path(__file__).resolve().parents[1]
V = ("2023-03-20", "2023-04-02")
T = ("2023-04-10", "2023-04-12")
FIXED = ["is_weekend_d+{horizon}", "is_weekday_d+{horizon}"]


class InProcessPool:
    """The worker pool in the test's own process: what a trial's run costs is mostly the pool's start."""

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
    pytest.importorskip("optuna")
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")
    monkeypatch.setenv(bayes.ENV_POLL, "0.05")
    monkeypatch.setenv(bayes.ENV_WAIT_TIMEOUT, "120")  # a trial nobody finishes fails a test instead of hanging it
    monkeypatch.delenv(bayes.ENV_WORKERS, raising=False)
    monkeypatch.setattr("epftoolbox2.models.base.ProcessPoolExecutor", InProcessPool)
    with threadpool_limits(limits=1):  # what a pool's worker runs on: a fit's bits depend on its BLAS threads
        yield


@pytest.fixture(scope="module")
def df():
    return make_market_data(start="2023-01-01", days=110, horizon=2, noise=5.0, seed=3)


def make(params):
    """OLS with a window and a subset of the drivers."""
    names = [f"{column}_d+{{horizon}}" for column in params["drivers"]] + FIXED
    return OLSModel(names, training_window=params["window"], name="ols")


SPACE = {"window": [14, 28, 42], "drivers": Subset(["load", "wind"])}


def search(**kwargs):
    arguments = dict(n_trials=6, seed=0, rungs=[{"every_nth_day": 4}, {"every_nth_day": 1}], keep=0.5)
    arguments.update(kwargs)
    return BayesSearch(make, SPACE, **arguments)


# ---------------------------------------------------------------------------------------------------------------------
# What a trial may read
# ---------------------------------------------------------------------------------------------------------------------


def test_no_trial_reads_past_the_validation_end(df, monkeypatch):
    """Rows after the validation end poisoned with NaN: the same table as the clean frame, no NaN anywhere, and every trial's
    frame ends on the validation end."""
    poisoned = df.copy()
    after = poisoned.index.tz_localize(None).normalize() > pd.Timestamp(V[1])
    poisoned.loc[after, :] = np.nan
    seen = []
    real = ModelPipeline.run

    def spy(self, data, *args, **kwargs):
        seen.append(data.index.tz_localize(None).normalize().max())
        return real(self, data, *args, **kwargs)

    monkeypatch.setattr(ModelPipeline, "run", spy)
    clean = search().run(df, horizon=2, validation=V).table()
    dirty = search().run(poisoned, horizon=2, validation=V).table()
    pd.testing.assert_frame_equal(clean, dirty)
    assert set(seen) == {pd.Timestamp(V[1])}
    assert clean["validation_mae"].notna().all() and np.isfinite(clean["validation_mae"]).all()


def test_the_targets_after_the_validation_end_are_never_scored(df):
    """The price of the H days after the validation end (the test period's) poisoned with a huge finite value: the table is the
    clean frame's, since the forecasts for those days are made and not scored."""
    poisoned = df.copy()
    day = poisoned.index.tz_localize(None).normalize()
    test_days = (day > pd.Timestamp(V[1])) & (day <= pd.Timestamp(V[1]) + pd.Timedelta(days=2))
    poisoned.loc[test_days, "price"] = 1e6
    clean = search().run(df, horizon=2, validation=V)
    dirty = search().run(poisoned, horizon=2, validation=V)
    pd.testing.assert_frame_equal(clean.table(), dirty.table())
    assert clean.table()["validation_mae"].max() < 100
    assert clean.record["search"]["data_through"] == V[1]


def test_the_cut_is_on_local_days():
    frame = make_market_data(start="2023-03-20", days=10, horizon=1)
    cut = bayes.cut_frame(frame, "2023-03-26")
    local = cut.index.tz_localize(None)
    assert local.max() == pd.Timestamp("2023-03-26 23:00") and local.min() == pd.Timestamp("2023-03-20")
    assert len(cut) == 7 * 24 - 1  # 26 March has 23 hours in Warsaw


def test_a_frame_too_short_for_a_trials_window_stops_the_search(df):
    """28 days before the validation start and windows of 56 to 364 days: the first validation forecasts would train on 28
    days whatever the window, so the search raises at the first such trial, naming the day the frame must start on; one
    that reaches runs."""
    short = df[df.index.tz_localize(None).normalize() >= pd.Timestamp("2023-02-20")]
    windowed = BayesSearch(lambda p: make({"window": p["window"], "drivers": ["load"]}), {"window": [56, 84, 364]}, n_trials=3,
                           sampler="random", seed=0)  # fmt: skip
    with pytest.raises(
        ValueError, match=r"training_window=\d+ the validation forecast .* but the frame starts on 2023-02-20"
    ) as refused:
        windowed.run(short, horizon=2, validation=V)
    assert any("trial of the settings {'window': " in note for note in refused.value.__notes__)

    # window 27 at horizon 1: rows from 20 February, the first day of the frame; a lag of a day needs the 19th
    def lagging(params):
        return OLSModel(params["lists"] + FIXED, training_window=27, name="ols")

    plain = BayesSearch(lagging, {"lists": [["load_d+{horizon}"]]}, n_trials=1, rungs=[{"every_nth_day": 7}])
    assert plain.run(short, horizon=1, validation=V).table()["validation_mae"].notna().all()
    lagged = BayesSearch(
        lagging, {"lists": [["load_d+{horizon}", "price_d-1"]]}, n_trials=1, rungs=[{"every_nth_day": 7}]
    )
    with pytest.raises(
        ValueError, match="and its price_d-1 reads 1 day before that, but the frame starts on 2023-02-20"
    ):
        lagged.run(short.assign(**{"price_d-1": calendar_shift(short["price"], -1)}), horizon=1, validation=V)


def test_a_target_published_late_reads_further_back(monkeypatch):
    """`newest_target="published"` with the price known 48 hours after it: a forecast trains on rows ending days before D-1,
    so a frame long enough with the price out after an hour is too short, and the search names the day it must start on."""
    full = make_market_data(start="2022-12-01", days=140, horizon=2, noise=5.0, seed=3)
    frame = full[full.index.tz_localize(None).normalize() >= pd.Timestamp("2023-02-17")]
    validation = ("2023-03-20", "2023-03-26")

    def rules(lag):
        return InformationSet("11:45", "Europe/Warsaw", rules={
            "load": Availability.published("10:00", 7), "wind": Availability.published("10:00", 7),
            "is_weekend": Availability.static(), "is_weekday": Availability.static(),
            "price": Availability.realised(lag)})  # fmt: skip

    published = BayesSearch(
        lambda p: OLSModel(PREDICTORS, training_window=p["w"], newest_target="published", name="m"),
        {"w": [28]},
        n_trials=1,
        rungs=[{"every_nth_day": 7}],
    )
    table = published.run(frame, horizon=2, validation=validation, information_set=rules("1h")).table()
    assert table["validation_mae"].notna().all()
    with pytest.raises(ValueError, match="Start the frame on 2023-02-16 or earlier"):
        published.run(frame, horizon=2, validation=validation, information_set=rules("48h"))


def with_week_lag(start):
    """The frame from `start`, with the price of a week before built from the frame itself: missing on its first 7 days."""
    frame = make_market_data(start="2022-11-01", days=200, horizon=2, noise=5.0, seed=3)
    frame = frame[frame.index.tz_localize(None).normalize() >= pd.Timestamp(start)].copy()
    frame["price_d-7"] = calendar_shift(frame["price"], -7)
    return frame


WEEK_LAGGED = PREDICTORS + ["price_d-7"]


def week_lagged(ctx):
    return list(WEEK_LAGGED)


@pytest.mark.parametrize("predictors", [WEEK_LAGGED, week_lagged], ids=["list", "function"])
def test_a_lag_in_the_planned_lists_reads_further_back(predictors):
    """The day lag of a predictor function's lists counts as a fixed list's does: read from its plan."""
    searching = BayesSearch(
        lambda p: OLSModel(predictors, training_window=p["w"], name="m"),
        {"w": [28]},
        n_trials=1,
        rungs=[{"every_nth_day": 7}],
    )
    validation = ("2023-03-20", "2023-03-26")
    # the latest start the check lets through gives the long frame's scores to the bit
    reaching = searching.run(with_week_lag("2023-02-11"), horizon=2, validation=validation).table()
    longer = searching.run(with_week_lag("2022-12-01"), horizon=2, validation=validation).table()
    assert reaching["validation_mae"].notna().all()
    pd.testing.assert_frame_equal(reaching, longer, check_exact=True)
    with pytest.raises(
        ValueError, match="price_d-7 reads 7 days before that.*Start the frame on 2023-02-11 or earlier"
    ):
        searching.run(with_week_lag("2023-02-12"), horizon=2, validation=validation)


def count_fits(monkeypatch):
    fits, own = [], OLSModel._fit_predict

    def counted(self, train_x, train_y, test_x):
        fits.append(len(train_y))
        return own(self, train_x, train_y, test_x)

    monkeypatch.setattr(OLSModel, "_fit_predict", counted)
    return fits


def test_a_day_the_first_rung_leaves_out_is_checked_before_any_fit(monkeypatch):
    """A list with the week's lag on Tuesdays alone, and a first rung that issues on Mondays: the frame that is too short for the
    Tuesday is refused before the first rung spends a fit, not by the second one."""
    fits = count_fits(monkeypatch)

    def on_tuesdays(ctx):
        return WEEK_LAGGED if ctx.issue_day.weekday() == 1 else PREDICTORS

    searching = BayesSearch(
        lambda p: OLSModel(on_tuesdays, training_window=p["w"], name="m"),
        {"w": [28]},
        n_trials=1,
        rungs=[{"every_nth_day": 7}, {"every_nth_day": 1}],
    )
    arguments = dict(horizon=2, validation=("2023-03-20", "2023-03-26"), engine="off")
    with pytest.raises(ValueError, match="issued on 2023-03-21 .*Start the frame on 2023-02-12 or earlier"):
        searching.run(with_week_lag("2023-02-13"), **arguments)
    assert not fits
    assert searching.run(with_week_lag("2023-02-12"), **arguments).table()["validation_mae"].notna().all()
    assert set(fits) == {28}


def test_a_search_accepts_no_shorter_fits_of_a_shape_model(monkeypatch):
    """`min_native_days=` lets a run train on fewer days than the window, so trials of windows of 14 and 28 days on a frame of
    21 would be one model with one score: refused before any fit, where a run of the model warns."""
    from epftoolbox2.models import ShapeModel

    frame = make_market_data(start="2023-01-20", days=30, freq="15min", horizon=1, noise=5.0)
    hourly = frame["price"].groupby(frame.index.floor("h")).transform("mean")
    frame["fc_d+1"] = calendar_shift(hourly, 1)
    fits = count_fits(monkeypatch)

    def shape(params):
        learner = OLSModel(["load_d+{horizon}", "wind_d+{horizon}"], training_window=params["w"], fit_intercept=True)
        return ShapeModel("fc_d+{horizon}", learner, min_native_days=5, name="s")

    arguments = dict(horizon=1, validation=("2023-02-10", "2023-02-11"), freq="15min")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        with pytest.raises(ValueError, match="training_window=28 .* Start the frame on 2023-01-12 or earlier"):
            BayesSearch(shape, {"w": [28]}, n_trials=1).run(frame, **arguments)
        assert not fits
        assert (
            BayesSearch(shape, {"w": [14]}, n_trials=1).run(frame, **arguments).table()["validation_mae"].notna().all()
        )
    with pytest.warns(UserWarning, match="Start the frame on 2023-01-12 or earlier.*runs as asked: min_native_days=5"):
        shape({"w": 28}).run(frame, "2023-02-10", "2023-02-11", horizon=1, freq="15min")


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        (dict(validation=V, test=T), ValueError, "never reads the test period"),
        (dict(validation="previous_year"), ValueError, "one search per"),
        (dict(validation=None), ValueError, "validation=\\(start, end\\)"),
    ],
)
def test_what_a_search_refuses(df, kwargs, error, message):
    with pytest.raises(error, match=message):
        search().run(df, horizon=1, **kwargs)


def test_a_dict_of_zones_is_refused(df):
    with pytest.raises(TypeError, match="one frame"):
        search().run({"PL": df}, horizon=1, validation=V)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(sampler="grid"), "sampler"),
        (dict(n_trials=0), "n_trials"),
        (dict(keep=0), "keep"),
        (dict(keep=1.5), "keep"),
        (dict(rungs=[]), "rungs"),
        (dict(rungs=[{"every_nth_day": 0}]), "every_nth_day"),
        (dict(rungs=[{"every": 2}]), "every_nth_day"),
        (dict(rungs=[{"every_nth_day": 2, "seeds": 0}]), "seeds"),
    ],
)
def test_settings_are_checked_when_built(kwargs, message):
    with pytest.raises(ValueError, match=message):
        search(**kwargs)


@pytest.mark.parametrize(
    "space, message",
    [
        ({}, "non-empty"),
        ({"a": []}, "at least one"),
        ({"a": (1.0, 1.0)}, "low < high"),
        ({"a": (0.0, 1.0, "log")}, "low > 0"),
        ({"a": (0.0, 1.0, "linear")}, "range is"),
        ({"a[0]": [1, 2]}, "without"),
        ({"a": "abc"}, "list of choices"),
        ({"a": [object()]}, "must be None"),
    ],
)
def test_a_space_is_checked_when_built(space, message):
    with pytest.raises((ValueError, TypeError), match=message):
        BayesSearch(make, space)


def test_rung_seeds_raise_for_a_model_without_seeds_before_the_dear_rungs(df, monkeypatch):
    """OLS has no seeds: a later rung's seeds fail the first trial before it runs, not after rung 0 is spent."""
    runs = []
    monkeypatch.setattr(ModelPipeline, "run", lambda self, *a, **k: runs.append(1))
    with pytest.raises(ValueError, match="rungs\\[1\\] sets seeds=3, and OLSModel has no seeds parameter"):
        search(rungs=[{"every_nth_day": 4}, {"every_nth_day": 1, "seeds": 3}]).run(df, horizon=1, validation=V)
    assert runs == []


# ---------------------------------------------------------------------------------------------------------------------
# One worker: the same table twice; OLS windows and subsets
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sampler", ["tpe", "random"])
def test_a_fixed_seed_with_one_worker_gives_the_same_table_twice(df, sampler):
    first = search(sampler=sampler, n_trials=12).run(df, horizon=1, validation=V)
    second = search(sampler=sampler, n_trials=12).run(df, horizon=1, validation=V)
    pd.testing.assert_frame_equal(first.table(), second.table())
    assert first.record == second.record
    other = search(sampler=sampler, n_trials=12, seed=1).run(df, horizon=1, validation=V)
    assert not first.table()[["window", "drivers"]].equals(other.table()[["window", "drivers"]])


def test_each_score_is_the_models_validation_mae_on_the_rungs_days(df):
    result = search(n_trials=4).run(df, horizon=1, validation=V)
    table = result.table()
    for row in table.itertuples():
        model = make({"window": row.window, "drivers": row.drivers})
        for r, every in ((0, 4), (1, 1)):
            mae = getattr(row, f"mae_r{r}")
            if np.isnan(mae):
                continue
            pipeline = ModelPipeline()
            pipeline.add_model(model)
            report = pipeline.run(df, horizon=1, validation=V, validation_every=every)
            records = list(report.refs["ols"].iter_records())
            scored = [r_ for r_ in records if r_["target_date"] <= V[1]]  # a later target is the test period's
            assert mae == math.fsum(abs(r_["prediction"] - r_["actual"]) for r_ in scored) / len(scored)  # exact
            assert getattr(row, f"forecasts_r{r}") == len(scored)
    calendar = IssueCalendar("1h", df.index.tz, (1,))
    # every day, over the spring switch, but for 3 April
    assert table["forecasts_r1"].dropna().unique().tolist() == [calendar.count(*V) - 24]
    assert table["forecasts_r0"].dropna().unique().tolist() == [calendar.count(*V, 4)]  # 20, 24, 28 March and 1 April
    assert calendar.count(*V, 4) == 4 * 24 and calendar.count(*V) < 14 * 24


def test_a_trial_that_skips_a_key_gets_no_score(df):
    """A NaN in the wind on one validation issue day: every trial that reads the wind skips it and fails, with the reason,
    so it isn't compared on fewer, easier keys."""
    holed = df.copy()
    day = holed.index.tz_localize(None).normalize() == pd.Timestamp("2023-03-24")
    holed.loc[day & (holed.index.hour == 5), "wind_d+1"] = np.nan
    result = BayesSearch(
        make, {"window": [28], "drivers": Subset(["load", "wind"])}, sampler="random", n_trials=8, seed=0
    ).run(holed, horizon=1, validation=V)
    table = result.table()
    reads_wind = table["drivers"].map(lambda drivers: "wind" in drivers)
    assert reads_wind.any() and (~reads_wind).any()
    assert table.loc[reads_wind, "validation_mae"].isna().all()
    assert table.loc[reads_wind, "error"].str.contains("missing_test_predictors").all()
    assert table.loc[~reads_wind, "validation_mae"].notna().all()
    assert set(result.ranking()) == set(table.loc[~reads_wind, "trial"])


def test_a_subset_under_its_min_size_is_proposed_again_and_takes_no_slot(df, monkeypatch):
    """A proposal under min_size is no setting of the search: it is told failed, takes none of the n_trials slots and runs
    nothing, and the record counts it."""
    runs = []
    real = ModelPipeline.run
    monkeypatch.setattr(ModelPipeline, "run", lambda self, *a, **k: runs.append(1) or real(self, *a, **k))
    result = BayesSearch(
        make, {"window": [28], "drivers": Subset(["load", "wind"], min_size=2)}, sampler="random", n_trials=6, seed=0
    ).run(df, horizon=1, validation=V)
    table = result.table()
    assert len(table) == 6 and (table["drivers"].map(len) == 2).all() and table["validation_mae"].notna().all()
    assert len(runs) == 6 and result.record["rejected"] > 0


@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_a_strict_min_size_still_gives_every_trial(df, monkeypatch, sampler):
    def score(self, values, r, run):
        return bayes._Score(float(len(values["g"])), 1, 1, None)

    monkeypatch.setattr(BayesSearch, "_score", score)
    table = (
        BayesSearch(make, {"g": Subset(list("abcdef"), min_size=5)}, sampler=sampler, n_trials=40, rungs=None)
        .run(df, horizon=1, validation=V)
        .table()
    )
    assert len(table) == 40 and table["validation_mae"].notna().all() and (table["g"].map(len) >= 5).all()


def test_a_min_size_no_proposal_reaches_raises(df, monkeypatch):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    impossible = BayesSearch(make, {"g": Subset(list("abcdefghijkl"), min_size=12)}, sampler="random", n_trials=2)
    with pytest.raises(ValueError, match="hardly ever proposes enough items"):
        impossible.run(df, horizon=1, validation=V)


def test_numpy_values_in_a_space_are_saved_as_python_ones(df, monkeypatch, tmp_path):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    space = {"x": (np.float64(0.0), np.float64(1.0)), "k": list(np.arange(4)), "s": Subset(np.array(["a", "b"]))}
    result = BayesSearch(make, space, n_trials=4, rungs=None).run(df, horizon=1, validation=V)
    result.save(tmp_path / "np.yaml")
    loaded = SearchResult.load(tmp_path / "np.yaml")
    assert loaded.record == result.record
    assert {
        type(value) for trial in loaded.record["trials"] for value in (trial["params"]["x"], trial["params"]["k"])
    } == {
        float,
        int,
    }
    assert loaded.record["search"]["space"]["k"] == {"choice": [0, 1, 2, 3]}


class FakeReport:
    """What `score_ref` reads of a run's validation report."""

    def __init__(self, records, planned, skipped=None):
        self._records = records
        self._counts = {"model": "m", "planned": planned, "produced": len(records), "missing": planned - len(records)}
        self._counts.update(skipped or {})

    def forecast_counts(self):
        return pd.DataFrame([self._counts])

    @property
    def refs(self):
        records = self._records

        class Ref:
            def iter_records(self, cols=None):
                return iter(records)

        return {"m": Ref()}


def test_a_score_counts_every_planned_key_but_those_with_no_row():
    records = [{"prediction": 1.0, "actual": 2.0}, {"prediction": 3.0, "actual": float("nan")}]
    assert bayes.score_ref(FakeReport(records, 3, {"missing_test_row": 1}), "m") == bayes._Score(1.0, 1, 3, None)
    lacking = bayes.score_ref(FakeReport(records, 3, {"missing_test_predictors": 1}), "m")
    assert lacking.mae is None and "missing_test_predictors" in lacking.error
    nan = bayes.score_ref(FakeReport([{"prediction": float("nan"), "actual": 1.0}], 1), "m")
    assert nan.mae is None and "not finite" in nan.error
    assert (
        bayes.score_ref(FakeReport([{"prediction": 1.0, "actual": float("nan")}], 1), "m").error
        == "no forecast has an actual"
    )


def test_a_score_leaves_out_the_targets_after_through():
    """A forecast for a day after the validation end is made and counted, never scored: its actual is the test period's."""
    records = [
        {"target_date": "2023-04-02", "prediction": 1.0, "actual": 2.0},
        {"target_date": "2023-04-03", "prediction": 1.0, "actual": 1e6},
    ]
    assert bayes.score_ref(FakeReport(records, 2), "m", through="2023-04-02") == bayes._Score(1.0, 1, 2, None)
    assert bayes.score_ref(FakeReport(records, 2), "m").mae > 1e5


def test_a_score_is_the_same_whatever_order_the_pool_finished_in():
    rng = np.random.default_rng(1)
    records = [{"prediction": float(p), "actual": float(a)} for p, a in rng.normal(50, 30, (2000, 2))]
    scores = set()
    for seed in range(20):
        order = np.random.default_rng(seed).permutation(len(records))
        scores.add(bayes.score_ref(FakeReport([records[i] for i in order], len(records)), "m").mae)
    assert len(scores) == 1


# ---------------------------------------------------------------------------------------------------------------------
# Successive halving
# ---------------------------------------------------------------------------------------------------------------------


def fake_score(self, values, r, run):
    """A cheap stand-in for a trial's run: a smooth function of the settings, worse on cheap rungs."""
    value = (values["x"] - 0.3) ** 2 + 0.01 * values["k"] + 0.1 / (r + 1)
    return bayes._Score(value, 10 * (r + 1), 10 * (r + 1), None)


def fake_search(**kwargs):
    arguments = dict(
        space={"x": (0.0, 1.0), "k": [0, 1, 2, 3]},
        n_trials=100,
        seed=0,
        rungs=[{"every_nth_day": 8}, {"every_nth_day": 2}, {"every_nth_day": 1}],
        keep=1 / 3,
    )
    arguments.update(kwargs)
    return BayesSearch(make, **arguments)


@pytest.mark.parametrize("sampler", ["tpe", "random"])
def test_100_trials_keeping_a_third_promote_33_then_11(df, monkeypatch, sampler):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    result = fake_search(sampler=sampler).run(df, horizon=1, validation=V)
    table = result.table()
    assert len(table) == 100 and table["mae_r0"].notna().all()
    assert table["mae_r1"].notna().sum() == 33 and table["mae_r2"].notna().sum() == 11
    first, second = result.record["promoted"]
    assert first == table.sort_values(["mae_r0", "trial"])["trial"].tolist()[:33]
    assert second == table.dropna(subset=["mae_r1"]).sort_values(["mae_r1", "trial"])["trial"].tolist()[:11]
    assert result.ranking()[:11] == table.dropna(subset=["mae_r2"]).sort_values(["mae_r2", "trial"])["trial"].tolist()
    assert len(result.finalists()) == 11
    assert table["rung"].value_counts().to_dict() == {0: 67, 1: 22, 2: 11}


def rung_record(r, mae, state="complete", error=None):
    return {"rung": r, "every_nth_day": [4, 1][r], "seeds": None, "state": state, "validation_mae": mae, "forecasts": 10,
            "planned": 10, "error": error}  # fmt: skip


def test_a_trial_that_fails_a_dearer_rung_is_left_out_of_the_ranking():
    """Trial 1 had the best cheap score, was promoted and skipped keys on the dear rung: its cheap score doesn't stand, so it is
    neither ranked nor a finalist, and the cheaper trials rank after the finalist."""
    trials = [
        (0, [rung_record(0, 5.0), rung_record(1, 5.5)]),
        (1, [rung_record(0, 4.0), rung_record(1, None, "failed", "forecast 9 of 10 planned keys")]),
        (2, [rung_record(0, 6.0)]),
        (3, [rung_record(0, 7.0)]),
    ]
    record = {
        "epftoolbox2_search": 1,
        "name": "ols_bayes",
        "search": {
            "space": {"window": {"choice": [14, 28, 42, 56]}},
            "rungs": [{"every_nth_day": 4, "seeds": None}, {"every_nth_day": 1, "seeds": None}],
            "validation": list(V),
        },
        "trials": [
            {"trial": n, "params": {"window": [14, 28, 42, 56][n]}, "warm_start": False, "model": None, "rungs": rungs}
            for n, rungs in trials
        ],
        "promoted": [[1, 0]],
        "chosen": [],
    }
    result = SearchResult(record)
    assert result.ranking() == [0, 2, 3] and result.finalists() == [0]


def test_best_below_the_finalists_warns_and_choices_shows_no_validation_score_for_them(df, monkeypatch):
    def score(self, values, r, run):
        if r == 2 and not failed:  # the first trial to reach the last rung skips keys there
            failed.append(values)
            return bayes._Score(None, 5, 10, "forecast 5 of 10 planned keys (skipped: {'fit_error': 5})")
        return fake_score(self, values, r, run)

    failed = []
    monkeypatch.setattr(BayesSearch, "_score", score)
    result = fake_search(n_trials=30, sampler="random").run(df, horizon=1, validation=V)
    table = result.table().set_index("trial")
    dropped = table.index[table["error"].notna()].tolist()
    assert len(dropped) == 1 and dropped[0] not in result.ranking()
    finalists = result.finalists()
    assert len(finalists) == 2  # 3 promoted to the last rung, one failed there
    with pytest.warns(UserWarning, match="reaches below the 2 finalist"):
        models = result.best(3, make=lambda params: make({"window": 28, "drivers": ["load"]}))
    assert [model._search["rung"] for model in models] == [2, 2, 1]
    assert {model._search["top_rung"] for model in models} == {2}
    pipeline = ModelPipeline()
    for model in models:
        pipeline.add_model(model)
    rows = pipeline.run(df, horizon=1, validation=V, test=T).choices()
    assert rows["validation_mae"].isna().tolist() == [False, False, True]
    assert rows["gap"].isna().tolist() == [False, False, True] and rows["test_mae"].notna().all()


def test_tpe_proposes_better_settings_than_its_random_start(df, monkeypatch):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    table = fake_search(rungs=None, n_trials=60).run(df, horizon=1, validation=V).table()
    assert table["mae_r0"].iloc[30:].median() < table["mae_r0"].iloc[:10].median()


def test_a_failed_trial_counts_as_tried_and_is_not_promoted(df, monkeypatch):
    def failing(self, values, r, run):
        if values["k"] == 0:
            return bayes._Score(None, 3, 10, "forecast 3 of 10 planned keys (skipped: {'fit_error': 7})")
        return fake_score(self, values, r, run)

    monkeypatch.setattr(BayesSearch, "_score", failing)
    result = fake_search(n_trials=30, rungs=[{"every_nth_day": 4}, {"every_nth_day": 1}], keep=0.5).run(
        df, horizon=1, validation=V
    )
    table = result.table()
    assert table["mae_r1"].notna().sum() == min(15, (table["k"] != 0).sum())
    assert table.loc[table["k"] == 0, "error"].str.contains("fit_error").all()
    assert not set(result.record["promoted"][0]) & set(table.loc[table["k"] == 0, "trial"])


def test_an_exception_in_a_trial_stops_the_search_and_marks_the_trial(df, monkeypatch, tmp_path):
    def broken(self, values, r, run):
        raise RuntimeError("planted")

    monkeypatch.setattr(BayesSearch, "_score", broken)
    journal = tmp_path / "s.journal"
    with pytest.raises(RuntimeError, match="planted"):
        fake_search(n_trials=5, storage=journal).run(df, horizon=1, validation=V)
    import optuna

    study = optuna.load_study(
        study_name=bayes.STUDY, storage=bayes.BayesSearch(make, SPACE, storage=journal)._storage()
    )
    trials = study.get_trials()
    assert [t.state.name for t in trials] == ["FAIL"] and "planted" in trials[0].user_attrs["error"]


# ---------------------------------------------------------------------------------------------------------------------
# Storage: resume, other settings, two processes, requeue
# ---------------------------------------------------------------------------------------------------------------------


def test_a_rerun_on_its_journal_resumes_and_gives_the_same_result(df, monkeypatch, tmp_path):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    journal = tmp_path / "s.journal"
    first = fake_search(n_trials=20, storage=journal).run(df, horizon=1, validation=V)
    calls = []
    monkeypatch.setattr(BayesSearch, "_score", lambda *a: calls.append(1) or fake_score(*a))
    again = fake_search(n_trials=20, storage=journal).run(df, horizon=1, validation=V)
    assert calls == [] and again.record == first.record
    pd.testing.assert_frame_equal(again.table(), fake_search(n_trials=20).run(df, horizon=1, validation=V).table())


def test_a_resume_with_another_make_is_refused(df, tmp_path):
    """A search stopped by an error and resumed after `make` was edited would rank trials of two models: refused, while a
    resume with the same `make` goes on and best() of its saved result needs that make."""
    journal = tmp_path / "s.journal"
    calls = {"n": 0}

    def crashing(params):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("worker crashed")
        return make(params)

    def edited(params):
        return OLSModel(["load_d+{horizon}"] + FIXED, training_window=params["window"], name="ols")

    settings = dict(n_trials=4, seed=0, rungs=search().rungs, keep=0.5, storage=journal, sampler="random")
    with pytest.raises(RuntimeError, match="worker crashed"):
        BayesSearch(crashing, SPACE, **settings).run(df, horizon=1, validation=V)
    with pytest.raises(ValueError, match="scored with another model than make builds now"):
        BayesSearch(edited, SPACE, **settings).run(df, horizon=1, validation=V)
    result = search(n_trials=4, storage=journal, sampler="random").run(df, horizon=1, validation=V)
    trials = result.record["trials"]
    assert all(trial["model"] for trial in trials if trial["rungs"][0]["state"] == "complete")
    assert [trial["model"] for trial in trials if "worker crashed" in str(trial["rungs"][0]["error"])] == [None]
    result.save(tmp_path / "s.yaml")
    loaded = SearchResult.load(tmp_path / "s.yaml")
    assert loaded.best(1, make=make)[0].name == "ols_bayes_00"
    with pytest.raises(ValueError, match="make builds another model"):
        loaded.best(1, make=edited)


def test_the_fingerprint_sees_edits_inside_predictor_functions(tmp_path, monkeypatch):
    """A function of the script edited between runs, one of an importable module edited and reloaded, and one with no source
    (compiled from text) whose constants changed: each changes the fingerprint. A global it reads but doesn't define is not
    seen (the documented limit)."""

    def with_wind(ctx):
        return ["load_d+{horizon}", "wind_d+{horizon}"]

    first = bayes.model_fingerprint(OLSModel(with_wind, training_window=28, name="ols"))

    def with_wind(ctx):  # noqa: F811 (edited between runs: wind swapped for solar)
        return ["load_d+{horizon}", "solar_d+{horizon}"]

    assert bayes.model_fingerprint(OLSModel(with_wind, training_window=28, name="ols")) != first
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "searched_lists", None)
    del sys.modules["searched_lists"]  # gone again after the test (monkeypatch restores its absence)
    module = tmp_path / "searched_lists.py"
    module.write_text("def fn(ctx):\n    return ['load_d+{horizon}', 'wind_d+{horizon}']\n")
    import importlib

    import searched_lists

    before = bayes.model_fingerprint(OLSModel(searched_lists.fn, training_window=28, name="ols"))
    module.write_text("def fn(ctx):\n    return ['load_d+{horizon}']\n")
    importlib.invalidate_caches()
    importlib.reload(searched_lists)
    assert bayes.model_fingerprint(OLSModel(searched_lists.fn, training_window=28, name="ols")) != before
    compiled = {}
    for text in (
        "def fn(ctx):\n    return ['load_d+{horizon}', 'wind_d+{horizon}']\n",
        "def fn(ctx):\n    return ['load_d+{horizon}', 'solar_d+{horizon}']\n",
        "def fn(ctx, names=('load_d+{horizon}',)):\n    return list(names)\n",
        "def fn(ctx, names=('wind_d+{horizon}',)):\n    return list(names)\n",
    ):
        namespace = {}
        exec(compile(text, "<generated>", "exec"), namespace)  # no source to read: its code, constants and defaults
        compiled[text] = bayes.model_fingerprint(OLSModel(namespace["fn"], training_window=28, name="ols"))
    assert len(set(compiled.values())) == 4

    def with_default(ctx, names=("load_d+{horizon}", "wind_d+{horizon}")):
        return list(names)

    by_default = bayes.model_fingerprint(OLSModel(with_default, training_window=28, name="ols"))

    def with_default(ctx, names=("load_d+{horizon}", "solar_d+{horizon}")):  # noqa: F811 (a default edited: no bytecode moves)
        return list(names)

    assert bayes.model_fingerprint(OLSModel(with_default, training_window=28, name="ols")) != by_default
    named = ["load_d+{horizon}"]

    def from_a_named_default(ctx, names=named):  # the default's value, which the source shows only by its name
        return list(names)

    before = bayes.model_fingerprint(OLSModel(from_a_named_default, training_window=28, name="ols"))
    named.append("wind_d+{horizon}")
    assert bayes.model_fingerprint(OLSModel(from_a_named_default, training_window=28, name="ols")) != before
    held = ["load_d+{horizon}"]

    def from_global(ctx):
        return list(held)

    unseen = bayes.model_fingerprint(OLSModel(from_global, training_window=28, name="ols"))
    held.append("wind_d+{horizon}")
    assert bayes.model_fingerprint(OLSModel(from_global, training_window=28, name="ols")) == unseen


def test_the_fingerprint_is_the_same_in_another_process(tmp_path):
    """No memory address or hash seed in it: a function with an object default and a set constant, fingerprinted in two
    processes with different hash seeds, gives one value (a resume in another process compares it)."""
    (tmp_path / "searched_lists2.py").write_text(
        "def helper():\n    return None\n\n"
        "def fn(ctx, call=helper, extra=object):\n"
        "    return ['load_d+{horizon}'] if ctx in {'a', 'b', 'c'} else ['wind_d+{horizon}']\n"
    )
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import searched_lists2\n"
        "from epftoolbox2.models import OLSModel\nfrom epftoolbox2.tune.bayes import model_fingerprint\n"
        "print(model_fingerprint(OLSModel(searched_lists2.fn, training_window=28, name='ols')))"
    )
    seen = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT)}
        done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        seen.add(done.stdout.strip().splitlines()[-1])
    assert len(seen) == 1


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(n_trials=21), "n_trials"),
        (dict(seed=1), "seed"),
        (dict(space={"x": (0.0, 2.0), "k": [0, 1, 2, 3]}), "space"),
        (dict(keep=0.5), "keep"),
    ],
)
def test_a_journal_of_another_search_is_refused(df, monkeypatch, tmp_path, change, message):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    journal = tmp_path / "s.journal"
    fake_search(n_trials=20, storage=journal).run(df, horizon=1, validation=V)
    with pytest.raises(ValueError, match=f"other settings or data \\({message}"):
        fake_search(**{"n_trials": 20, "storage": journal, **change}).run(df, horizon=1, validation=V)


def test_a_journal_of_other_data_is_refused(df, monkeypatch, tmp_path):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    journal = tmp_path / "s.journal"
    fake_search(n_trials=5, storage=journal).run(df, horizon=1, validation=V)
    changed = df.copy()
    changed.iloc[100, 0] += 1.0
    with pytest.raises(ValueError, match="data_hash"):
        fake_search(n_trials=5, storage=journal).run(changed, horizon=1, validation=V)


def test_a_journal_is_of_the_data_without_a_filled_target(df, monkeypatch, tmp_path):
    """The trials read a filled price as missing (`_imputed.without_filled`), so the journal's hash is of that frame: one scored
    against filled prices, whose hash was of the filled frame, isn't resumed."""
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    hole = df.index[100:103]
    raw = df.copy()
    raw.loc[hole, "price"] = np.nan
    filled = ImputeTransformer("price").transform(raw)
    fake_search(n_trials=5, storage=tmp_path / "s.journal").run(filled, horizon=1, validation=V)
    unmarked = filled.assign(price_imputed=0)  # the same numbers, taken for prices
    with pytest.raises(ValueError, match="data_hash"):
        fake_search(n_trials=5, storage=tmp_path / "s.journal").run(unmarked, horizon=1, validation=V)
    empty = filled.assign(price=raw["price"], price_imputed=0)  # what the trials read
    fake_search(n_trials=5, storage=tmp_path / "s.journal").run(empty, horizon=1, validation=V)


def test_the_engine_is_the_pipeline_s_default_and_a_journal_keeps_its_own(df, monkeypatch, tmp_path):
    """`engine` None is "on" for a new search, as `ModelPipeline()`'s default, and is recorded so. A journal written with "off"
    (every journal written before the default changed records it) resumes on "off" when no engine is given, its trials
    scored on the model path, and an explicit other engine refuses, as any other setting does."""
    engines = []

    def scoring(self, values, r, run):
        engines.append(run.pipeline["engine"])
        return fake_score(self, values, r, run)

    monkeypatch.setattr(BayesSearch, "_score", scoring)

    import optuna

    def recorded(journal):
        storage = BayesSearch(make, SPACE, storage=journal)._storage()
        return optuna.load_study(study_name=bayes.STUDY, storage=storage).user_attrs[bayes._SETTINGS]["engine"]

    new = tmp_path / "new.journal"
    fake_search(n_trials=5, storage=new).run(df, horizon=1, validation=V)
    assert recorded(new) == "on" and set(engines) == {"on"}
    fake_search(n_trials=5, storage=new).run(df, horizon=1, validation=V, engine="on")
    with pytest.raises(ValueError, match="other settings or data \\(engine"):
        fake_search(n_trials=5, storage=new).run(df, horizon=1, validation=V, engine="off")

    old = tmp_path / "old.journal"
    first = fake_search(n_trials=5, storage=old).run(df, horizon=1, validation=V, engine="off")
    engines.clear()
    resumed = fake_search(n_trials=5, storage=old).run(df, horizon=1, validation=V)
    assert recorded(old) == "off" and set(engines) <= {"off"}
    assert resumed.table().equals(first.table())
    with pytest.raises(ValueError, match="other settings or data \\(engine"):
        fake_search(n_trials=5, storage=old).run(df, horizon=1, validation=V, engine="on")


def test_a_journal_scored_under_the_old_mask_default_is_refused_with_the_way_back(df, monkeypatch, tmp_path):
    """`binary_mask=None` read a fit's binary columns on the test's first day up to 2.3 and reads them from its own rows now,
    and a pipeline file leaves None out: the fingerprint of a default model must change, or a journal resumed across the
    change would rank trials scored under the two rules together. A default model hashes as `binary_mask="fit"` (the same
    rule), refit models and `"first_day"` as before, and trials of the old fingerprint refuse with the way back, which then
    resumes."""
    from epftoolbox2.models import LassoCVModel
    from epftoolbox2.tune.bayes import model_fingerprint

    names = ["load_d+{horizon}"]
    assert model_fingerprint(OLSModel(names, training_window=21)) != "4300a12278913673"  # the default's up to 2.3
    assert model_fingerprint(LassoCVModel(names, training_window=21)) != "0fc97b9537d4ab87"
    assert model_fingerprint(OLSModel(names, training_window=21)) == model_fingerprint(
        OLSModel(names, training_window=21, binary_mask="fit")
    )
    assert model_fingerprint(OLSModel(names, training_window=21), _old_default=True) == "4300a12278913673"
    weekly = OLSModel(names, training_window=21, refit="7D")
    assert model_fingerprint(weekly) == model_fingerprint(weekly, _old_default=True)  # a refit's rule never changed

    def old_trials(self, values, r, run):  # scored before the change: the fingerprint a trial then stored
        return bayes._Score(
            values["window"] / 100, 10, 10, model=model_fingerprint(self.make(dict(values)), _old_default=True)
        )

    def first_day(params):
        model = make(params)
        model.binary_mask = "first_day"
        return model

    journal = tmp_path / "s.journal"
    monkeypatch.setattr(BayesSearch, "_score", old_trials)
    BayesSearch(make, SPACE, n_trials=4, seed=0, storage=journal, sampler="random").run(df, horizon=1, validation=V)
    with pytest.raises(ValueError, match="Build the model with binary_mask='first_day' in make"):
        BayesSearch(make, SPACE, n_trials=4, seed=0, storage=journal, sampler="random").run(df, horizon=1, validation=V)
    BayesSearch(first_day, SPACE, n_trials=4, seed=0, storage=journal, sampler="random").run(
        df, horizon=1, validation=V
    )


def residual_make(params):
    """A ResidualModel over an OLS base without refit: the base's default mask rule changed, the residual's own didn't."""
    from epftoolbox2.models import ResidualModel

    base = OLSModel(
        [f"{column}_d+{{horizon}}" for column in params["drivers"]] + FIXED, training_window=params["window"]
    )
    return ResidualModel(base=base, learner=OLSModel(FIXED), name="ols")


def old_journal(make_, fingerprint, journal, df, monkeypatch):
    """A journal of `make_`'s search whose trials stored `fingerprint(model)`, as trials scored before a default changed did."""

    def scored(self, values, r, run):
        return bayes._Score(values["window"] / 100, 10, 10, model=fingerprint(self.make(dict(values))))

    monkeypatch.setattr(BayesSearch, "_score", scored)
    BayesSearch(make_, SPACE, n_trials=4, seed=0, storage=journal, sampler="random").run(df, horizon=1, validation=V)


def test_a_residual_journal_whose_base_had_the_old_mask_default_is_refused(df, monkeypatch, tmp_path):
    """A ResidualModel always refits, but its base without refit read its masks on the first day up to 2.3: the nested base's
    rule is in the fingerprint too, so its old trials refuse, naming the base, and a base with `binary_mask="first_day"`
    resumes them. A base with refit, whose rule never changed, hashes as before."""
    from epftoolbox2.tune.bayes import model_fingerprint

    model = residual_make({"window": 28, "drivers": ["load"]})
    assert model_fingerprint(model) != model_fingerprint(model, _old_default=True)
    model.base.refit = "7D"
    assert model_fingerprint(model) == model_fingerprint(model, _old_default=True)

    def first_day_base(params):
        model = residual_make(params)
        model.base.binary_mask = "first_day"
        return model

    journal = tmp_path / "s.journal"
    old_journal(residual_make, lambda model: model_fingerprint(model, _old_default=True), journal, df, monkeypatch)
    with pytest.raises(ValueError, match="Build its base with binary_mask='first_day' in make"):
        BayesSearch(residual_make, SPACE, n_trials=4, seed=0, storage=journal, sampler="random").run(
            df, horizon=1, validation=V
        )
    BayesSearch(first_day_base, SPACE, n_trials=4, seed=0, storage=journal, sampler="random").run(
        df, horizon=1, validation=V
    )


def test_an_mlp_daily_journal_scored_with_standardised_inputs_says_why_it_is_refused(df, monkeypatch, tmp_path):
    """MLPDailyModel's inputs were standardised by default up to 2.3 and go through the Invariant now: its old trials refuse
    with that reason and the way back, `scaler="standard"`, which then resumes."""
    from epftoolbox2.models import MLPDailyModel
    from epftoolbox2.tune.bayes import model_fingerprint

    def mlp(params, **kwargs):
        return MLPDailyModel(["price_h05_d-1"], hidden=[8], training_window=params["window"], name="mlp", **kwargs)

    journal = tmp_path / "s.journal"
    old_journal(
        mlp,
        lambda model: model_fingerprint(mlp({"window": model.training_window}, scaler="standard")),
        journal,
        df,
        monkeypatch,
    )
    with pytest.raises(ValueError, match="standardised inputs, its default up to 2.3.*scaler='standard'"):
        BayesSearch(mlp, SPACE, n_trials=4, seed=0, storage=journal, sampler="random").run(df, horizon=1, validation=V)
    standard = BayesSearch(
        lambda params: mlp(params, scaler="standard"), SPACE, n_trials=4, seed=0, storage=journal, sampler="random"
    )
    standard.run(df, horizon=1, validation=V)


def test_several_workers_need_a_storage(df, monkeypatch):
    monkeypatch.setenv(bayes.ENV_WORKERS, "2")
    with pytest.raises(ValueError, match="storage="):
        search().run(df, horizon=1, validation=V)


WORKER = """
import json, os, sys, time
sys.path.insert(0, {root!r})
from tests.test_tune import fake_score, fake_search, V
from tests.synthetic import make_market_data
from epftoolbox2.tune import BayesSearch, bayes

log = {log!r}
joined = []

def logged(self, values, r, run):
    if not joined:  # wait, once, until both workers are in: each then takes trials, however late the other started
        with open(log + ".started", "a") as f:
            f.write(str(os.getpid()) + "\\n")
        deadline = time.time() + 120
        while len(set(open(log + ".started").read().split())) < 2 and time.time() < deadline:
            time.sleep(0.05)
        joined.append(True)
    with open(log, "a") as f:
        f.write(json.dumps({{"pid": os.getpid(), "rung": r, "values": values}}) + "\\n")
    time.sleep(0.1)
    return fake_score(self, values, r, run)

BayesSearch._score = logged
df = make_market_data(start="2023-01-01", days=110, horizon=2, noise=5.0, seed=3)
result = fake_search(n_trials={n}, storage={journal!r}).run(df, horizon=1, validation=V)
result.save({out!r} + "." + os.environ["EPF_TUNE_WORKER"] + ".yaml")
"""


def run_cli(*args, env=None, timeout=300):
    return subprocess.run(
        [sys.executable, "-c", "from epftoolbox2.cli import main; main()", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def worker_env(tmp_path):
    env = {key: value for key, value in os.environ.items() if not key.startswith("EPF_TUNE")}
    env.update(
        {
            bayes.ENV_POLL: "0.05",
            bayes.ENV_WAIT_TIMEOUT: "120",
            "MAX_PROCESSES": "1",
            "THREADS_PER_PROCESS": "1",
            "PYTHONPATH": str(ROOT),
        }
    )
    return env


def test_two_processes_on_one_journal_finish_every_trial_once(tmp_path):
    """`epf tune --workers 2`: both workers take trials, each (rung, trial) is evaluated once, and both write one result."""
    log, journal, out = tmp_path / "calls.jsonl", tmp_path / "s.journal", tmp_path / "result"
    script = tmp_path / "search.py"
    script.write_text(
        textwrap.dedent(WORKER.format(root=str(ROOT), log=str(log), n=12, journal=str(journal), out=str(out)))
    )
    done = run_cli("tune", str(script), "--workers", "2", env=worker_env(tmp_path))
    assert done.returncode == 0, done.stdout + done.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len({call["pid"] for call in calls}) == 2  # both took trials
    first, second = (SearchResult.load(tmp_path / f"result.{i}.yaml") for i in (0, 1))
    assert first.record == second.record
    table = first.table()
    assert len(table) == 12 and table["mae_r0"].notna().all()
    assert table["mae_r1"].notna().sum() == 4 and table["mae_r2"].notna().sum() == 1
    by_rung = {r: [call for call in calls if call["rung"] == r] for r in (0, 1, 2)}
    assert [len(by_rung[r]) for r in (0, 1, 2)] == [12, 4, 1]  # each trial of each rung once
    for r in (1, 2):
        evaluated = sorted(json.dumps(call["values"], sort_keys=True) for call in by_rung[r])
        promoted = first.record["promoted"][r - 1]
        expected = sorted(json.dumps(first.params(number), sort_keys=True) for number in promoted)
        assert evaluated == expected


def test_requeue_marks_a_dead_workers_trial_and_a_rerun_redoes_its_slot(df, monkeypatch, tmp_path):
    import optuna

    journal = tmp_path / "s.journal"
    calls = {"n": 0}

    def dies(self, values, r, run):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return fake_score(self, values, r, run)

    monkeypatch.setattr(BayesSearch, "_score", dies)
    with pytest.raises(KeyboardInterrupt):
        fake_search(n_trials=6, storage=journal, rungs=None).run(df, horizon=1, validation=V)
    storage = BayesSearch(make, SPACE, storage=journal)._storage()
    study = optuna.load_study(study_name=bayes.STUDY, storage=storage)
    interrupted = [t for t in study.get_trials() if t.user_attrs.get("interrupted")]
    assert len(interrupted) == 1  # a KeyboardInterrupt marks its trial itself
    # A trial left running by a process killed outright between ask and suggest: what --requeue is for.
    stuck = study.ask()
    done = bayes.requeue(journal)
    assert done["requeued"] == [(bayes.STUDY, stuck.number)] and done["notes"] == []
    assert (
        optuna.load_study(study_name=bayes.STUDY, storage=storage).get_trials()[stuck.number].user_attrs["interrupted"]
    )
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    result = fake_search(n_trials=6, storage=journal, rungs=None).run(df, horizon=1, validation=V)
    table = result.table()
    assert len(table) == 6 and table["mae_r0"].notna().all()
    assert stuck.number not in table["trial"].tolist() and interrupted[0].number not in table["trial"].tolist()


class Killed(BaseException):
    """A worker killed outright: no handler of the search runs."""


def test_a_later_rungs_trial_killed_before_its_settings_is_requeued_with_its_parents(df, monkeypatch, tmp_path):
    """Killed between a rung-1 trial's ask and its suggest: --requeue enqueues the parent's rung-0 settings (the trial has
    none), and the rerun scores exactly the promoted trials' settings."""
    journal = tmp_path / "s.journal"
    settings = dict(n_trials=6, storage=journal, rungs=[{"every_nth_day": 4}, {"every_nth_day": 1}], keep=0.5)
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    real = bayes._Space.suggest

    def suggest(self, trial):
        if "trial" in trial.user_attrs:
            raise Killed
        return real(self, trial)

    monkeypatch.setattr(bayes._Space, "suggest", suggest)
    with pytest.raises(Killed):
        fake_search(**settings).run(df, horizon=1, validation=V)
    monkeypatch.setattr(bayes._Space, "suggest", real)
    done = bayes.requeue(journal)
    assert [name for name, _ in done["requeued"]] == [f"{bayes.STUDY}:rung1"]
    seen = []
    monkeypatch.setattr(BayesSearch, "_score", lambda self, values, r, run: seen.append((r, values)) or fake_score(self, values, r, run))  # fmt: skip
    result = fake_search(**settings).run(df, horizon=1, validation=V)
    promoted = result.record["promoted"][0]
    expected = sorted(json.dumps(result.params(number), sort_keys=True) for number in promoted)
    assert sorted(json.dumps(values, sort_keys=True) for r, values in seen if r == 1) == expected
    assert result.table()["mae_r1"].notna().sum() == 3


def test_an_interrupted_warm_start_trial_is_put_back(df, monkeypatch, tmp_path):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    last_year = fake_search(n_trials=30).run(df, horizon=1, validation=V)
    journal = tmp_path / "s.journal"

    def dies_on_the_first(self, values, r, run):
        raise KeyboardInterrupt

    monkeypatch.setattr(BayesSearch, "_score", dies_on_the_first)
    with pytest.raises(KeyboardInterrupt):
        fake_search(n_trials=10, warm_start=last_year, storage=journal).run(df, horizon=1, validation=V)
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    result = fake_search(n_trials=10, warm_start=last_year, storage=journal).run(df, horizon=1, validation=V)
    warm = result.table()[lambda table: table["warm_start"]]
    assert sorted(json.dumps(result.params(n), sort_keys=True) for n in warm["trial"]) == sorted(
        json.dumps(last_year.params(n), sort_keys=True) for n in last_year.finalists()
    )
    assert warm["mae_r0"].notna().all() and len(result.table()) == 10


def test_a_study_whose_creator_stopped_says_how_to_recover(df, monkeypatch, tmp_path):
    import optuna

    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    monkeypatch.setenv(bayes.ENV_SETUP_TIMEOUT, "0.2")
    # rung 0 created and never set up: nothing ran
    journal = tmp_path / "zero.journal"
    optuna.create_study(storage=BayesSearch(make, SPACE, storage=journal)._storage(), study_name=bayes.STUDY)
    with pytest.raises(TimeoutError, match="No trial ran: remove the journal file"):
        fake_search(n_trials=4, storage=journal).run(df, horizon=1, validation=V)
    assert "never set up" in bayes.requeue(journal)["notes"][0]
    # rung 1 created by a worker killed before it enqueued the promoted trials
    journal = tmp_path / "one.journal"
    settings = dict(n_trials=6, storage=journal, rungs=[{"every_nth_day": 4}, {"every_nth_day": 1}], keep=0.5)
    real = bayes._set_up_rung

    def killed(*args, **kwargs):
        raise Killed

    monkeypatch.setattr(bayes, "_set_up_rung", killed)
    with pytest.raises(Killed):
        fake_search(**settings).run(df, horizon=1, validation=V)
    monkeypatch.setattr(bayes, "_set_up_rung", real)
    with pytest.raises(TimeoutError, match="epf tune --requeue"):
        fake_search(**settings).run(df, horizon=1, validation=V)
    assert bayes.requeue(journal)["notes"] == [f"Set up '{bayes.STUDY}:rung1', whose creator stopped before it did."]
    result = fake_search(**settings).run(df, horizon=1, validation=V)
    assert result.table()["mae_r1"].notna().sum() == 3


def test_a_worker_waiting_on_a_rung_names_the_trials_it_waits_for(df, monkeypatch, tmp_path):
    import optuna

    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    monkeypatch.setenv(bayes.ENV_WAIT_NOTE, "0.05")
    journal = tmp_path / "s.journal"
    searcher = fake_search(n_trials=3, storage=journal, rungs=None)
    searcher.run(df, horizon=1, validation=V)
    storage = searcher._storage()
    stuck = optuna.load_study(study_name=bayes.STUDY, storage=storage).ask()  # a trial of a worker that died, unmarked
    storage.set_trial_user_attr(stuck._trial_id, "surplus", False)
    looks = iter([False] * 5 + [True])
    monkeypatch.setattr(BayesSearch, "_rung_done", lambda self, storage, r: next(looks))
    with pytest.warns(
        UserWarning, match=rf"Still waiting for trial\(s\) \[{stuck.number}\] of rung 0 .*epf tune --requeue"
    ):
        searcher._wait_for_rung(storage, 0)


def test_a_worker_waiting_past_its_timeout_raises(df, monkeypatch, tmp_path):
    import optuna

    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    monkeypatch.setenv(bayes.ENV_WAIT_TIMEOUT, "0.2")
    journal = tmp_path / "s.journal"
    searcher = fake_search(n_trials=3, storage=journal, rungs=None)
    searcher.run(df, horizon=1, validation=V)
    stuck = optuna.load_study(study_name=bayes.STUDY, storage=searcher._storage()).ask()
    monkeypatch.setattr(BayesSearch, "_rung_done", lambda self, storage, r: False)
    with pytest.raises(TimeoutError, match=rf"for trial\(s\) \[{stuck.number}\] of rung 0 .*epf tune --requeue"):
        searcher._wait_for_rung(searcher._storage(), 0)


def test_epf_tune_requeue_reads_journals_alone(df, monkeypatch, tmp_path, capsys):
    import optuna

    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    journals = [tmp_path / "a.journal", tmp_path / "b.journal"]
    for journal in journals:
        fake_search(n_trials=3, storage=journal, rungs=None).run(df, horizon=1, validation=V)
    stuck = optuna.load_study(
        study_name=bayes.STUDY, storage=BayesSearch(make, SPACE, storage=journals[1])._storage()
    ).ask()
    monkeypatch.setattr(sys, "argv", ["epf", "tune", "--requeue", *map(str, journals)])
    cli.main()
    out = capsys.readouterr().out
    assert "a.journal: 0 interrupted trial(s) put back (none)" in out
    assert f"b.journal: 1 interrupted trial(s) put back ({bayes.STUDY} trial {stuck.number})" in out
    monkeypatch.setattr(sys, "argv", ["epf", "tune", "--requeue", str(tmp_path / "nothing.journal")])
    with pytest.raises(SystemExit) as exit_:
        cli.main()
    assert exit_.value.code == 2 and "No journal file" in capsys.readouterr().out


def test_epf_tune_refuses_a_missing_script(tmp_path, monkeypatch, capsys):
    for argv, message in (([str(tmp_path / "nothing.py")], "No such script"), ([], "needs a search script")):
        monkeypatch.setattr(sys, "argv", ["epf", "tune", *argv])
        with pytest.raises(SystemExit) as exit_:
            cli.main()
        assert exit_.value.code == 2 and message in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------------
# Warm start, the result, best() and provenance
# ---------------------------------------------------------------------------------------------------------------------


def test_warm_start_enqueues_last_years_best(df, monkeypatch, tmp_path):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    last_year = fake_search(n_trials=30).run(df, horizon=1, validation=V)
    last_year.save(tmp_path / "last.yaml")
    finalists = last_year.finalists()
    assert len(finalists) == 3
    for warm in (tmp_path / "last.yaml", last_year):
        this_year = fake_search(n_trials=30, seed=7, warm_start=warm).run(df, horizon=1, validation=V)
        table = this_year.table()
        assert table["warm_start"].tolist() == [True] * 3 + [False] * 27
        assert [this_year.params(n) for n in range(3)] == [last_year.params(n) for n in finalists]
        assert this_year.record["search"]["warm_start"] == str(tmp_path / "last.yaml")


def test_warm_start_leaves_out_what_the_space_cant_hold(df, monkeypatch, tmp_path):
    monkeypatch.setattr(BayesSearch, "_score", fake_score)
    last_year = fake_search(n_trials=30).run(df, horizon=1, validation=V)
    finalists = [last_year.params(n) for n in last_year.finalists()]
    xs = sorted(params["x"] for params in finalists)
    assert xs[0] < xs[-1]
    cut = (xs[0] + xs[-1]) / 2  # a space that holds some finalists' x and not the others'
    with pytest.warns(UserWarning, match="left out"):
        this_year = fake_search(n_trials=10, space={"x": (0.0, cut), "k": [0, 1, 2, 3]}, warm_start=last_year).run(
            df, horizon=1, validation=V
        )
    held = [params for params in finalists if params["x"] <= cut]
    assert 0 < len(held) < len(finalists)
    assert [this_year.params(n) for n in range(len(held))] == held
    assert this_year.table()["warm_start"].sum() == len(held)


def test_best_gives_ordinary_models_named_after_the_search(df, tmp_path):
    result = search(n_trials=6).run(df, horizon=1, validation=V)
    models = result.best(2)
    assert [model.name for model in models] == ["ols_bayes_00", "ols_bayes_01"]
    assert [type(model) for model in models] == [OLSModel, OLSModel]
    first = result.params(result.ranking()[0])
    assert models[0].training_window == first["window"]
    assert models[0].predictors == [f"{c}_d+{{horizon}}" for c in first["drivers"]] + FIXED
    assert result.record["chosen"] == [
        {"k": 2, "seeds": None, "models": [{"name": m.name, "trial": n} for m, n in zip(models, result.ranking())]}
    ]
    with pytest.raises(ValueError, match="best\\(7\\)"):
        result.best(7)
    with pytest.raises(ValueError, match="no seeds parameter"):
        result.best(1, seeds=4)


def test_save_holds_the_space_every_trial_and_the_choice_and_loads_back(df, tmp_path):
    result = search(n_trials=6).run(df, horizon=1, validation=V)
    models = result.best(1)
    assert models[0]._search["file"] is None
    result.save(tmp_path / "s.yaml")
    assert models[0]._search["file"] == str(tmp_path / "s.yaml")
    loaded = SearchResult.load(tmp_path / "s.yaml")
    assert loaded.record == result.record
    pd.testing.assert_frame_equal(loaded.table(), result.table())
    saved = loaded.record
    assert saved["search"]["space"] == {
        "window": {"choice": [14, 28, 42]},
        "drivers": {"subset": ["load", "wind"], "min_size": 0},
    }
    assert saved["search"]["validation"] == list(V) and saved["search"]["data_through"] == V[1]
    assert [trial["trial"] for trial in saved["trials"]] == list(range(6))
    assert all(
        set(rung) >= {"rung", "every_nth_day", "validation_mae", "forecasts"}
        for t in saved["trials"]
        for rung in t["rungs"]
    )
    assert saved["chosen"][0]["models"][0]["name"] == "ols_bayes_00"
    with pytest.raises(ValueError, match="pass make="):
        loaded.best(1)
    before = (tmp_path / "s.yaml").read_text()
    again = loaded.best(1, make=make)
    assert again[0].training_window == models[0].training_window
    assert (tmp_path / "s.yaml").read_text() == before  # a loaded result's best() leaves the file
    result.best(2)
    assert len(SearchResult.load(tmp_path / "s.yaml").record["chosen"]) == 2  # a best() after save() goes into the file
    assert not list(tmp_path.glob(".*partial"))


def test_a_chosen_models_manifest_and_report_say_where_it_was_chosen(df, tmp_path):
    result = search(n_trials=6).run(df, horizon=1, validation=V)
    result.save(tmp_path / "s.yaml")
    models = result.best(2)
    pipeline = ModelPipeline()
    for model in models:
        pipeline.add_model(model)
    pipeline.add_model(OLSModel(["load_d+{horizon}"] + FIXED, training_window=28, name="plain"))
    pipeline.add_evaluator(MAEEvaluator())
    report = pipeline.run(df, horizon=1, validation=V, test=T, save_dir=str(tmp_path / "run"))
    manifest = json.loads(manifest_path(tmp_path / "run" / "ols_bayes_00.jsonl").read_text())
    assert manifest["search"]["file"] == str(tmp_path / "s.yaml") and manifest["search"]["trial"] == result.ranking()[0]
    assert "search" not in json.loads(manifest_path(tmp_path / "run" / "plain.jsonl").read_text())
    for shown in (report, report.validation, pipeline.report(tmp_path / "run", horizon=1)):
        choices = shown.choices()
        assert choices["chosen"].tolist() == [["ols_bayes_00"], ["ols_bayes_01"]]
        assert choices["ensemble"].tolist() == ["ols_bayes"] * 2 and choices["candidates"].tolist() == [6, 6]
        summary = report.summary().set_index("model")
        for row in choices.itertuples():
            assert row.test_mae == pytest.approx(summary.loc[row.chosen[0], "MAE"], abs=1e-12)
            assert row.gap == pytest.approx(row.test_mae - row.validation_mae, abs=1e-12)
            assert (row.validation_start, row.validation_end, row.test_start, row.test_end) == (*V, *T)
    assert report.provenance().empty  # no card: nothing new in the licence table
    # every report of the run shows the same rows: of one window, of fewer horizons, aggregated
    whole = report.choices()
    for other in (
        pipeline.report(tmp_path / "run", horizon=1, validation=V),
        pipeline.report(tmp_path / "run", horizon=1, test=T),
        report.aggregate("1D", agg="mean"),
    ):
        pd.testing.assert_frame_equal(other.choices(), whole)
    assert whole.attrs["search"]["ols_bayes_00"]["trial"] == result.ranking()[0]


def test_a_chosen_model_is_never_tested_on_the_days_it_was_chosen_on(df, monkeypatch):
    """A test period starting on or before the search's validation end raises before any fit; one after it runs."""
    result = search(n_trials=4).run(df, horizon=1, validation=V)
    models = result.best(1)
    assert models[0]._search["data_through"] == V[1]
    fits = []
    real = OLSModel.run
    monkeypatch.setattr(OLSModel, "run", lambda self, *a, **k: fits.append(1) or real(self, *a, **k))
    for test in ((V[1], "2023-04-05"), ("2023-03-30", "2023-04-05")):
        with pytest.raises(ValueError, match="must not be scored on days its settings were chosen on"):
            ModelPipeline().add_model(models[0]).run(df, horizon=1, test=test)
        with pytest.raises(ValueError, match="chose it on data through 2023-04-02"):
            ModelPipeline().add_model(models[0]).run({"PL": df}, horizon=1, test=test)
    with pytest.raises(ValueError, match="must not be scored"):
        ModelPipeline().add_model(models[0]).run(
            df, horizon=1, validation=("2023-03-01", "2023-03-20"), test=(V[1], T[1])
        )
    assert fits == []
    ModelPipeline().add_model(models[0]).run(df, horizon=1, test=("2023-04-03", "2023-04-05"))
    ModelPipeline().add_model(models[0]).run(df, horizon=1, validation=V)  # no test: nothing to refuse
    assert len(fits) == 2


def test_a_final_run_of_other_forecasts_than_the_search_scored_warns(df, tmp_path):
    result = search(n_trials=4).run(df, horizon=1, validation=V)
    model = result.best(1)[0]
    assert (model._search["target"], model._search["horizons"], model._search["freq"]) == ("price", [1], "1h")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message=".*fewer than 28")
        ModelPipeline().add_model(model).run(df, horizon=1, test=T)  # what it was scored on: no warning
    with pytest.warns(UserWarning, match=r"scored it on horizons \[1\], and this run forecasts horizons \[1, 2\]"):
        ModelPipeline().add_model(model).run(df, horizon=2, test=T, save_dir=str(tmp_path))
    with pytest.warns(UserWarning, match="horizons"):  # the report reads what the run made from the manifest
        ModelPipeline().add_model(model).report(tmp_path, horizons=[1], test=T)


def test_the_search_record_survives_yaml_for_the_refusal_and_the_choices_row(df, tmp_path):
    """`best(1)` -> `save` -> `load`: the model keeps where it was chosen (a `search:` block next to its params), so a run of
    the loaded pipeline refuses a test on the search's days and shows the model's row in choices()."""
    model = search(n_trials=2).run(df, horizon=1, validation=V).best(1)[0]
    plain = OLSModel(["load_d+{horizon}"] + FIXED, training_window=28, name="plain")
    pipeline = ModelPipeline().add_model(model).add_model(plain)
    pipeline.save(tmp_path / "p.yaml")
    saved = yaml.safe_load((tmp_path / "p.yaml").read_text())["models"]
    assert saved[0]["search"] == json.loads(json.dumps(model._search)) and "search" not in saved[1]
    loaded = ModelPipeline.load(tmp_path / "p.yaml")
    assert loaded.models[0]._search == saved[0]["search"] and not hasattr(loaded.models[1], "_search")
    with pytest.raises(ValueError, match="chose it on data through 2023-04-02"):
        loaded.run(df, horizon=1, test=(V[1], T[1]))
    choices = loaded.run(df, horizon=1, test=T).choices()
    assert choices["kind"].tolist() == ["search"] and choices["chosen"].tolist() == [["ols_bayes_00"]]
    assert ModelPipeline.load(tmp_path / "p.yaml").to_dict() == pipeline.to_dict()  # the round trip writes it back


def write_frame_csv(df, path):
    columns = ["price", "load_d+1", "wind_d+1", "is_weekend_d+1", "is_weekday_d+1"]
    csv = df[columns].tz_convert("UTC").reset_index(names="datetime")
    csv["datetime"] = csv["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    csv.to_csv(path, index=False)
    return path


def workflow_of(tmp_path, csv, models, test, **environment):
    config = {
        **({"environment": environment} if environment else {}),
        "data_pipeline": {
            "start": "2023-01-01",
            "end": "2023-04-19",
            "sources": [{"class": "CsvSource", "params": {"file_path": str(csv)}}],
            "transformers": [{"class": "TimezoneTransformer", "params": {"target_tz": "Europe/Warsaw"}}],
        },
        "model_pipeline": {
            "test": list(test),
            "target": "price",
            "horizon": 1,
            "save_dir": str(tmp_path / "results"),
            "models": models,
            "evaluators": [{"class": "MAEEvaluator", "params": {}}],
        },  # fmt: skip
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    return Workflow.load(path)


def test_a_workflow_and_an_array_task_refuse_a_searched_model_on_its_days_and_report_its_row(df, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match="below the 1 finalist"):
        models = search(n_trials=2).run(df, horizon=1, validation=V).best(2)
    entries = ModelPipeline().add_model(models[0]).add_model(models[1]).to_dict()["models"]
    csv = write_frame_csv(df, tmp_path / "frame.csv")
    with pytest.raises(ValueError, match="must not be scored on days its settings were chosen on"):
        workflow_of(tmp_path, csv, entries, (V[1], T[1])).run()
    with pytest.raises(ValueError, match="must not be scored on days its settings were chosen on"):
        workflow_of(tmp_path, csv, entries, (V[1], T[1]), model_index=1, models_per_task=1).run()
    workflow_of(tmp_path, csv, entries, T, model_index=0, models_per_task=1).run()
    workflow_of(tmp_path, csv, entries, T, model_index=1, models_per_task=1).run()
    report = workflow_of(tmp_path, csv, entries, T).report()
    choices = report.choices()
    assert choices["chosen"].tolist() == [["ols_bayes_00"], ["ols_bayes_01"]]
    assert choices["kind"].eq("search").all() and choices["candidates"].eq(2).all()
    assert choices["gap"].notna().tolist() == [True, False]  # the second is below the one finalist: no gap


def test_ensemble_choices_show_their_candidates_and_gap(df):
    pipeline = ModelPipeline()
    for window in (14, 28, 42):
        pipeline.add_model(OLSModel(["load_d+{horizon}"] + FIXED, training_window=window, name=f"w{window}"))
    from epftoolbox2.ensembles import AverageEnsemble

    pipeline.add_ensemble(AverageEnsemble(["w14", "w28", "w42"], top=2, name="top2"))
    pipeline.add_evaluator(MAEEvaluator())
    report = pipeline.run(df, horizon=1, validation=V, test=T)
    row = report.choices().iloc[0]
    assert row["candidates"] == 3
    assert row["test_mae"] == pytest.approx(report.summary().set_index("model").loc["top2", "MAE"], abs=1e-12)
    assert row["gap"] == pytest.approx(row["test_mae"] - row["validation_mae"], abs=1e-12)
    pd.testing.assert_frame_equal(report.validation.choices(), report.choices())
    alone = pipeline.run(df, horizon=1, validation=V)  # no test window: nothing to compare with yet
    assert math.isnan(alone.choices().iloc[0]["test_mae"]) and math.isnan(alone.choices().iloc[0]["gap"])


# ---------------------------------------------------------------------------------------------------------------------
# Imports and the extra
# ---------------------------------------------------------------------------------------------------------------------


def test_importing_the_package_or_the_module_imports_no_optuna():
    code = "import sys, epftoolbox2, epftoolbox2.tune; sys.exit('optuna' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=str(ROOT)).returncode == 0


def test_without_optuna_a_search_names_the_extra(df, monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)  # an import of it raises ImportError
    with pytest.raises(MissingExtraError, match=r"epftoolbox2\[tune\]"):
        search().run(df, horizon=1, validation=V)


# ---------------------------------------------------------------------------------------------------------------------
# A torch model: rung seeds in place of the model's
# ---------------------------------------------------------------------------------------------------------------------


def test_rung_seeds_replace_a_torch_models_seeds(df, monkeypatch):
    pytest.importorskip("torch")
    from epftoolbox2.models import MLPHourlyModel

    monkeypatch.setenv("TORCH_STACKS", "off")  # each model on its own, through the pool above
    seen = []
    real = ModelPipeline.run

    def spy(self, data, *args, **kwargs):
        seen.append((kwargs["validation_every"], self.models[0].seeds))
        return real(self, data, *args, **kwargs)

    monkeypatch.setattr(ModelPipeline, "run", spy)

    def make_mlp(params):
        return MLPHourlyModel(
            ["load_d+{horizon}", "wind_d+{horizon}"] + FIXED,
            hidden=[params["hidden"]],
            lr=params["lr"],
            training_window=21,
            refit="7D",
            max_epochs=3,
            seeds=5,
            device="cpu",
            name="mlp",
        )

    result = BayesSearch(
        make_mlp,
        {"hidden": [4, 8], "lr": (1e-3, 1e-2, "log")},
        sampler="random",
        n_trials=2,
        rungs=[{"every_nth_day": 7, "seeds": 1}, {"every_nth_day": 7, "seeds": 2}],
        keep=0.5,
    ).run(df, horizon=1, validation=("2023-03-27", "2023-04-02"))
    assert seen == [(7, 1), (7, 1), (7, 2)]
    models = result.best(1, seeds=3)
    assert models[0].seeds == 3 and models[0].name == "mlp_bayes_00"
    assert result.best(1)[0].seeds == 5  # the model as make builds it


def test_a_fingerprint_of_public_attributes_leaves_refit_from_out_at_its_default():
    """A model whose settings can't be saved (a predictor function of the script) is fingerprinted from its public
    attributes: `refit_from`, added later, is left out while None, so a fingerprint stored before it existed still matches,
    and counts once set."""

    def lists(ctx):
        return ["load_d+{horizon}"]

    model = OLSModel(lists, training_window=28, refit="7D", name="ols")
    before = OLSModel(lists, training_window=28, refit="7D", name="ols")
    del before.__dict__["refit_from"]  # what the model was before the setting existed
    assert bayes.model_fingerprint(model) == bayes.model_fingerprint(before)
    model.refit_from = "2024-01-01"
    assert bayes.model_fingerprint(model) != bayes.model_fingerprint(before)
