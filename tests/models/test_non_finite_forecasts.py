"""A forecast whose prediction is no finite number is no forecast: a `non_finite_forecast` skip record in its place.

`Spoiled` is least squares that forecasts NaN, +inf or -inf on the issue rows where a 0/1 flag of its own is 1 (a binary column,
which no scaler touches), as a diverged fit or an overflow would. Before, those were "ok" records: `summary()`'s `forecasts` and
`forecast_counts()`'s `produced` counted them while MAE and RMSE skipped them (pandas' `skipna`) and rMAE dropped their keys, so
a model was scored on fewer forecasts than its counts said, with no word.
"""

import datetime
import json
import math
import warnings
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest

from epftoolbox2.evaluators import MAEEvaluator, RMSEEvaluator, rMAEEvaluator
from epftoolbox2.models import OLSModel
from epftoolbox2.models._worker import (
    SKIP_NON_FINITE_FORECAST,
    _worker_init,
    member_mean,
    non_finite_outcome,
    non_finite_tasks,
)
from epftoolbox2.models.base import BaseModel
from epftoolbox2.pipelines import ModelPipeline
from epftoolbox2.results.checks import ForecastChecks
from epftoolbox2.results.store import read_records
from tests.synthetic import make_market_data

TEST = ("2023-03-06", "2023-03-12")
SPOILED_DAY = "2023-03-08"  # its forecasts of periods 3, 4 and 5 are NaN, +inf and -inf
FLAGS = {"spoil_nan": (3, math.nan), "spoil_pinf": (4, math.inf), "spoil_ninf": (5, -math.inf)}
INPUTS = ["load_d+{horizon}", "wind_d+{horizon}", "price_d-1"]


class InProcessPool:
    """The worker pool in the test's own process, as in tests/models/test_residual.py."""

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


class Spoiled(BaseModel):
    """Least squares with an intercept; its last three predictors are the flags of `FLAGS`, and a flag of 1 on the issue row
    makes the forecast that flag's value."""

    def __init__(self, predictors, training_window=28, name="spoiled"):
        super().__init__(predictors, training_window, name)

    @property
    def _model_kwargs(self):
        return {}

    def _fit_predict(self, train_x, train_y, test_x):
        for place, (_, value) in enumerate(FLAGS.values()):
            if test_x[0, place - len(FLAGS)] == 1.0:
                return value, []
        design = np.column_stack([np.ones(len(train_x)), train_x])
        coefficients = np.linalg.lstsq(design, train_y, rcond=None)[0]
        return float(coefficients[0] + test_x[0] @ coefficients[1:]), []


@pytest.fixture(scope="module")
def market():
    data = make_market_data(start="2023-01-01", days=80, horizon=1, noise=5.0, seed=4)
    local = data.index.tz_localize(None)
    for flag, (period, _) in FLAGS.items():
        data[flag] = ((local.normalize() == SPOILED_DAY) & (local.hour == period)).astype(np.float64)
    return data


def spoiled(name="spoiled"):
    return Spoiled(INPUTS + list(FLAGS), name=name)


def pipeline(**kwargs):
    return (
        ModelPipeline(**kwargs)
        .add_model(OLSModel(INPUTS, training_window=28, name="ols"))
        .add_model(spoiled())
        .add_evaluator(MAEEvaluator())
        .add_evaluator(RMSEEvaluator())
        .add_evaluator(rMAEEvaluator("ols"))
    )


def run(data, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*missing forecasts")
        return pipeline().run(data, *TEST, horizon=1, **kwargs)


def lines(path):
    return sorted(line for line in Path(path).read_text().splitlines() if line.strip())


def test_a_non_finite_prediction_is_a_skip_record_counted_as_no_forecast(market, tmp_path):
    """On file: a skip record per such key (status `non_finite_forecast`, `prediction` null, `actual` the issue row's target,
    `detail` the value). In the report: `produced` and `summary()`'s `forecasts` leave them out, `missing` and their reason's
    column count them, and MAE, RMSE and rMAE are on exactly the forecasts counted."""
    report = run(market, save_dir=tmp_path)
    planned = 7 * 24
    counts = report.forecast_counts().set_index("model")
    assert counts.loc["spoiled", ["planned", "produced", "missing", SKIP_NON_FINITE_FORECAST]].tolist() == [
        planned,
        planned - 3,
        3,
        3,
    ]
    assert counts.loc["ols", ["produced", SKIP_NON_FINITE_FORECAST]].tolist() == [planned, 0]
    summary = report.summary().set_index("model")
    assert summary.loc["spoiled", "forecasts"] == planned - 3

    every = list(read_records(tmp_path / "spoiled.jsonl", statuses=None))
    skips = sorted((r for r in every if r["status"] != "ok"), key=lambda r: r["hour"])
    assert [(r["run_date"], r["hour"], r["status"], r["detail"]) for r in skips] == [
        (SPOILED_DAY, 3, SKIP_NON_FINITE_FORECAST, "prediction nan"),
        (SPOILED_DAY, 4, SKIP_NON_FINITE_FORECAST, "prediction inf"),
        (SPOILED_DAY, 5, SKIP_NON_FINITE_FORECAST, "prediction -inf"),
    ]
    assert all(r["prediction"] is None and r["coefficients"] == [] for r in skips)
    actuals = {(r["run_date"], r["hour"]): r["actual"] for r in read_records(tmp_path / "ols.jsonl")}
    assert all(r["actual"] == actuals[(r["run_date"], r["hour"])] for r in skips)
    forecasts = [r for r in every if r["status"] == "ok"]
    assert len(forecasts) == planned - 3 and all(math.isfinite(r["prediction"]) for r in forecasts)
    assert "NaN" not in (tmp_path / "spoiled.jsonl").read_text()

    # The metrics are on the forecasts counted: by hand, over the keys both models have.
    errors = [abs(r["prediction"] - r["actual"]) for r in forecasts]
    assert summary.loc["spoiled", "MAE"] == pytest.approx(math.fsum(errors) / len(errors), abs=1e-12)
    common = {(r["run_date"], r["hour"]) for r in forecasts}
    ols = [r for r in read_records(tmp_path / "ols.jsonl") if (r["run_date"], r["hour"]) in common]
    ols_mae = math.fsum(abs(r["prediction"] - r["actual"]) for r in ols) / len(ols)
    assert summary.loc["spoiled", "rMAE"] == pytest.approx(summary.loc["spoiled", "MAE"] / ols_mae, rel=1e-12)

    # The same report from the files.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*missing forecasts")
        again = pipeline().report(tmp_path, *TEST, horizon=1)
    assert again.forecast_counts().equals(report.forecast_counts())
    assert again.summary().equals(report.summary())


def test_in_memory_the_key_has_no_record_and_is_counted(market):
    report = run(market)
    ref = report.refs["spoiled"]
    assert ref.produced == 7 * 24 - 3 and ref.skipped == {SKIP_NON_FINITE_FORECAST: 3}
    assert len(ref._results) == ref.produced and all(math.isfinite(r["prediction"]) for r in ref._results)


def test_a_resume_retries_the_keys_and_writes_nothing_new_and_a_rerun_gives_the_same_lines(market, tmp_path):
    """A skipped key is retried by a resume (the readers' rule: it isn't done) and comes back the same skip, which is not
    written again; two runs into fresh directories write the same records."""
    run(market, save_dir=tmp_path / "a")
    first = lines(tmp_path / "a" / "spoiled.jsonl")
    resumed = run(market, save_dir=tmp_path / "a")
    assert lines(tmp_path / "a" / "spoiled.jsonl") == first
    assert resumed.refs["spoiled"].skipped == {SKIP_NON_FINITE_FORECAST: 3}  # retried, counted again
    assert resumed.forecast_counts().set_index("model").loc["spoiled", "produced"] == 7 * 24 - 3
    run(market, save_dir=tmp_path / "b")
    assert lines(tmp_path / "b" / "spoiled.jsonl") == first


def test_under_checks_a_failing_day_stays_check_failed_and_without_the_finite_check_the_keys_are_skips(
    market, tmp_path
):
    """With the checks before export, a day with a non-finite forecast fails `finite` as before: every forecast of it is a
    `check_failed` skip. With `finite=False` the day passes and the non-finite keys are `non_finite_forecast` skips all the
    same."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*missing forecasts|.*check_failed|.*failed a check")
        checked = pipeline(checks=ForecastChecks()).run(market, *TEST, horizon=1, save_dir=tmp_path / "checked")
        lenient = pipeline(checks=ForecastChecks(finite=False)).run(
            market, *TEST, horizon=1, save_dir=tmp_path / "lenient"
        )
    assert checked.refs["spoiled"].skipped == {"check_failed": 24}
    assert lenient.refs["spoiled"].skipped == {SKIP_NON_FINITE_FORECAST: 3}
    statuses = {r["status"] for r in read_records(tmp_path / "lenient" / "spoiled.jsonl", statuses=None)}
    assert statuses == {"ok", SKIP_NON_FINITE_FORECAST}


def test_the_outcome_of_a_record_and_a_member_mean_of_both_infinities():
    with np.errstate(invalid="ignore"):  # inf - inf
        mean = member_mean([np.inf, -np.inf])
    assert math.isnan(mean)
    record = {"run_date": "2023-03-08", "hour": 2, "horizon": 1, "prediction": mean}
    assert non_finite_outcome(record) == "non_finite_forecast: prediction nan"
    assert non_finite_outcome({**record, "prediction": None}) == "non_finite_forecast: prediction None"
    assert non_finite_outcome({**record, "prediction": 1e308}) is None
    kept, skipped = non_finite_tasks(
        [record, {**record, "hour": 3, "prediction": 1.5}], first_day=datetime.date(2023, 3, 6)
    )
    assert [r["hour"] for r in kept] == [3]
    assert skipped == [((2, 1, 2), "non_finite_forecast: prediction nan")]
    assert json.dumps(kept)  # what is written is plain JSON
