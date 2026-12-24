"""A forecast whose prediction is no finite number is no forecast: a `non_finite_forecast` skip record in its place.

`Spoiled` is least squares that forecasts NaN, +inf or -inf on the issue rows where a 0/1 flag of its own is 1 (a binary column,
which no scaler touches), as a diverged fit or an overflow would. Before, those were "ok" records: `summary()`'s `forecasts` and
`forecast_counts()`'s `produced` counted them while MAE and RMSE skipped them (pandas' `skipna`) and rMAE dropped their keys, so
a model was scored on fewer forecasts than its counts said, with no word. Results written then still hold them, and every reader
takes such a record as the skip record it would be now.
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
from epftoolbox2.models import OLSModel, _engine_worker
from epftoolbox2.models._pooled import _pooled_init, _pooled_worker_init
from epftoolbox2.models._worker import (
    SKIP_NON_FINITE_FORECAST,
    _combined,
    _worker_init,
    member_mean,
    non_finite_outcome,
    non_finite_tasks,
)
from epftoolbox2.models.base import BaseModel
from epftoolbox2.models.pooled import PooledModel
from epftoolbox2.models.residual import ResidualModel
from epftoolbox2.pipelines import ModelPipeline
from epftoolbox2.results.checks import CHECK_FAILED, ForecastChecks, check_records, planned_periods
from epftoolbox2.results.parquet_store import convert
from epftoolbox2.results.ref import ModelResultRef
from epftoolbox2.results.report import EvaluationReport
from epftoolbox2.results.store import read_records
from tests.synthetic import make_market_data

TEST = ("2023-03-06", "2023-03-12")
SPOILED_DAY = "2023-03-08"  # its forecasts of periods 3, 4 and 5 are NaN, +inf and -inf
FLAGS = {"spoil_nan": (3, math.nan), "spoil_pinf": (4, math.inf), "spoil_ninf": (5, -math.inf)}
INPUTS = ["load_d+{horizon}", "wind_d+{horizon}", "price_d-1"]


_IN_PROCESS = {_engine_worker._engine_init: _engine_worker._engine_load, _pooled_init: _pooled_worker_init}


class InProcessPool:
    """Stands in for the worker pools (the models', the engine's, the pooled one), running their jobs in the test's process."""

    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
        _IN_PROCESS.get(initializer, _worker_init)(*initargs)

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
    for module in ("base", "_engine", "_pooled"):
        monkeypatch.setattr(f"epftoolbox2.models.{module}.ProcessPoolExecutor", InProcessPool)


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


def overflowing(name="ols", predictors=INPUTS, window=28, **kwargs):
    return OLSModel(predictors, training_window=window, name=name, **kwargs)


PATHS = {
    "the engine": (lambda: overflowing(), "on"),
    "a refit unit": (lambda: overflowing(refit="7D"), "off"),
    "the engine's refit unit": (lambda: overflowing(refit="7D"), "on"),
    "a list of windows": (lambda: overflowing(window=[28, 35]), "off"),
    "a refit unit's list of windows": (lambda: overflowing(refit="7D", window=[28, 35]), "off"),
    "a model with bounds": (lambda: overflowing(bounds=(-500, 4000)), "off"),
    "a pooled model": (lambda: PooledModel(overflowing(), name="ols"), "off"),
    "a residual model's learner": (
        lambda: ResidualModel(overflowing("base", INPUTS[:1]), overflowing(refit="1D"), training_window=28, name="ols"),
        "off",
    ),
}


@pytest.mark.parametrize("path", PATHS)
def test_an_overflow_on_the_way_back_is_a_skip_on_every_path_a_fit_runs(market, tmp_path, path):
    """An input of one issue row far out of its range: the prediction in scaled units is finite and overflows when it is mapped
    back, so nothing before the record's prediction could refuse it. Whatever runs the fit, the key is the same skip."""
    make, engine = PATHS[path]
    data = market.copy()
    data["wind_d+1"] /= data["wind_d+1"].std()  # a standard deviation near 1, so that the scaled value is finite
    row = data.index[(data.index.strftime("%Y-%m-%d") == SPOILED_DAY) & (data.index.hour == 3)]
    data.loc[row, "wind_d+1"] = 1e308
    zone = path == "a pooled model"  # which runs on frames by zone
    for save_dir in (tmp_path, None):
        frames = {"PL": data} if zone else data
        report = ModelPipeline(engine=engine).add_model(make()).run(frames, *TEST, horizon=1, save_dir=save_dir)
        ref = (report["PL"] if zone else report).refs["ols"]
        assert ref.produced == ref.count - 1 and ref.skipped == {SKIP_NON_FINITE_FORECAST: 1}
        assert all(math.isfinite(r["prediction"]) for r in ref.iter_records())
    written = (tmp_path / "PL" if zone else tmp_path) / "ols.jsonl"
    (skip,) = read_records(written, statuses=[SKIP_NON_FINITE_FORECAST])
    assert (skip["run_date"], skip["hour"], skip["prediction"]) == (SPOILED_DAY, 3, None)
    assert skip["detail"] in ("prediction inf", "prediction -inf", "prediction nan")  # NaN: windows of both signs
    assert "Infinity" not in written.read_text()


@pytest.mark.parametrize(
    "members, mean", [([math.inf, -math.inf], math.nan), ([1e308, 1.5e308], math.inf), ([1.0, math.nan], math.nan)]
)
def test_windows_whose_mean_is_no_number_give_a_record_not_an_error(members, mean):
    """`math.fsum` raises for these: a key that stopped the run, and every resume of it, for one bad forecast."""
    record = _combined({"hour": 3, "prediction": members[0], "coefficients": [1.0]}, members)
    assert record["prediction"] == mean or (math.isnan(mean) and math.isnan(record["prediction"]))
    assert record["member_predictions"] == pytest.approx(members, nan_ok=True) and record["coefficients"] == []


def test_a_residual_model_has_no_forecast_where_its_base_s_is_not_finite(market, tmp_path):
    model = ResidualModel(spoiled("base"), overflowing(refit="1D"), training_window=28, name="residual")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = ModelPipeline().add_model(model).run(market, *TEST, horizon=1, save_dir=tmp_path)
    assert report.refs["residual"].skipped == {"no_base_forecast": 3}


class NoNumber(BaseModel):
    @property
    def _model_kwargs(self):
        return {}

    def _fit_predict(self, train_x, train_y, test_x):
        return math.nan, []


def test_a_model_whose_every_forecast_is_not_finite_raises(market):
    """As a model that produces nothing for any other reason does."""
    model = NoNumber(INPUTS, training_window=28, name="diverged")
    with pytest.raises(RuntimeError, match=r"no forecasts produced \(168 planned\). Skipped: non_finite_forecast x168"):
        ModelPipeline().add_model(model).run(market, *TEST, horizon=1)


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


# --- results written before: "ok" records without a finite prediction --------------------------------------------------------


def as_written_before(path, statuses=True):
    """Rewrite a results file as it was written before: an "ok" record with the value where a `non_finite_forecast` skip record
    is; without `statuses`, as before D4's keys as well (no `status`, `list_hash`, `refit_anchor` or `revision`)."""
    out = []
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        if record["status"] == SKIP_NON_FINITE_FORECAST:
            record["prediction"] = float(record.pop("detail").removeprefix("prediction "))
            record["status"] = "ok"
        if not statuses:
            for key in ("status", "list_hash", "refit_anchor", "revision"):
                record.pop(key, None)
        out.append(json.dumps(record))
    Path(path).write_text("".join(line + "\n" for line in out))
    # The manifest of that run counted no such skip.
    manifest = Path(path).with_name("spoiled.manifest.json")
    held = json.loads(manifest.read_text())
    held.pop("skipped")
    manifest.write_text(json.dumps(held, indent=2))


def report_of(save_dir):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*missing forecasts")
        return pipeline().report(save_dir, *TEST, horizon=1)


@pytest.mark.parametrize("statuses", [True, False], ids=["statuses", "before statuses"])
@pytest.mark.parametrize("save_format", ["jsonl", "parquet"])
def test_a_file_written_before_loads_with_the_counts_of_one_written_now(market, tmp_path, save_format, statuses):
    """Its NaN and infinite records are no forecasts to any reader: the tables are those of the same run written now, and the
    keys are `missing` (without a reason, as the manifest of that run counted none, until a resume counts them)."""
    now = run(market, save_dir=tmp_path)
    summary, predictions = now.summary(), now.predictions()  # read now: the files are rewritten below
    as_written_before(tmp_path / "spoiled.jsonl", statuses)
    path = tmp_path / f"spoiled.{save_format}"
    if save_format == "parquet":
        convert(tmp_path, "parquet")
    before = report_of(tmp_path)
    counts = before.forecast_counts().set_index("model")
    assert counts.loc["spoiled", ["planned", "produced", "missing"]].tolist() == [7 * 24, 7 * 24 - 3, 3]
    assert before.summary().equals(summary)
    assert before.predictions().equals(predictions)
    ref = before.refs["spoiled"]
    assert ref.count_records() == 7 * 24 - 3 == len(list(ref.iter_records()))
    skips = sorted(read_records(path, statuses=[SKIP_NON_FINITE_FORECAST]), key=lambda r: r["hour"])
    assert [(r["hour"], r["prediction"], r["status"], r["detail"]) for r in skips] == [
        (3, None, SKIP_NON_FINITE_FORECAST, "prediction nan"),
        (4, None, SKIP_NON_FINITE_FORECAST, "prediction inf"),
        (5, None, SKIP_NON_FINITE_FORECAST, "prediction -inf"),
    ]
    assert len(list(read_records(path, statuses=None))) == 7 * 24


@pytest.mark.parametrize("save_format", ["jsonl", "parquet"])
def test_a_resume_of_a_file_written_before_retries_its_non_finite_keys(market, tmp_path, monkeypatch, save_format):
    """A resume forecasts those keys again. The same outcome writes nothing (the key reads as that skip already) and is counted
    under its reason; a finite one is the key's forecast from then on, beside the record it replaces."""
    run(market, save_dir=tmp_path)
    as_written_before(tmp_path / "spoiled.jsonl")
    if save_format == "parquet":
        convert(tmp_path, "parquet")
    path = tmp_path / f"spoiled.{save_format}"

    def held():
        return sorted(json.dumps(r) for r in read_records(path, statuses=None))

    before = held()
    for _ in range(2):
        resumed = run(market, save_dir=tmp_path, save_format=save_format)
        assert held() == before
        counts = resumed.forecast_counts().set_index("model").loc["spoiled"]
        assert counts[["produced", "missing", SKIP_NON_FINITE_FORECAST]].tolist() == [7 * 24 - 3, 3, 3]
    if save_format == "jsonl":
        assert "NaN" in path.read_text() and SKIP_NON_FINITE_FORECAST not in path.read_text()

    monkeypatch.setitem(FLAGS, "spoil_nan", (3, 0.25))  # in the scaled target's units
    monkeypatch.setitem(FLAGS, "spoil_pinf", (4, 0.25))
    healed = run(market, save_dir=tmp_path, save_format=save_format)
    counts = healed.forecast_counts().set_index("model").loc["spoiled"]
    assert counts[["produced", "missing", SKIP_NON_FINITE_FORECAST]].tolist() == [7 * 24 - 1, 1, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nor are the two records of a key a repeat
        read = {r["hour"]: r["prediction"] for r in read_records(path) if r["run_date"] == SPOILED_DAY}
    assert sorted(read) == [hour for hour in range(24) if hour != 5] and all(map(math.isfinite, read.values()))


@pytest.mark.parametrize(
    ("text", "finite"),
    [
        ("NaN", False),
        ("Infinity", False),
        ("-Infinity", False),
        ("null", False),
        ("1e400", False),  # JSON reads it as an infinity
        ("-1.5e-07", True),
        ("0", True),
    ],
)
def test_the_first_pass_and_the_record_agree_on_what_is_finite(tmp_path, text, finite):
    """The first pass of `read_records` reads the prediction off the line without parsing it, the second the parsed record: they
    must agree, or the file would be reported as changed while it was read."""
    path = tmp_path / "m.jsonl"
    line = '{"run_date": "2023-03-08", "target_date": "2023-03-09", "hour": 1, "horizon": 1, "prediction": %s, "actual": 1.0%s}\n'
    for end in ("", ', "status": "ok", "revision": 1'):
        path.write_text(line % (text, end))
        assert len(list(read_records(path))) == finite
        (record,) = read_records(path, statuses=None)
        assert record.get("status", "ok") == ("ok" if finite else SKIP_NON_FINITE_FORECAST)
        ref = ModelResultRef("m", path, 1, "2023-03-08", "2023-03-08", 1)
        assert ref.count_records() == finite and (ref.first_record() is not None) == finite
    # A record with no prediction at all isn't one that failed.
    path.write_text('{"run_date": "2023-03-08", "hour": 1, "horizon": 1, "actual": 1.0}\n')
    assert len(list(read_records(path))) == 1


def test_plain_lists_of_records_are_counted_alike():
    """One day of NaN forecasts in records passed in: `forecasts` and `produced` count what the metrics are on."""

    def records(prediction_of):
        return [
            {
                "run_date": f"2024-01-{day:02d}",
                "target_date": f"2024-01-{day + 1:02d}",
                "hour": hour,
                "horizon": 1,
                "prediction": prediction_of(day),
                "actual": 50.0,
            }
            for day in range(1, 11)
            for hour in range(24)
        ]

    given = records(lambda day: math.nan if day == 5 else 52.0)
    report = EvaluationReport(
        {"good": records(lambda day: 51.0), "bad": given}, [MAEEvaluator(), RMSEEvaluator(), rMAEEvaluator("good")]
    )
    summary = report.summary().set_index("model")
    assert summary.loc["bad", ["forecasts", "MAE", "RMSE", "rMAE"]].tolist() == [216, 2.0, 2.0, 2.0]
    counts = report.forecast_counts().set_index("model")
    assert counts.loc["bad", ["planned", "produced", "missing", SKIP_NON_FINITE_FORECAST]].tolist() == [
        240,
        216,
        24,
        24,
    ]
    assert counts.loc["good", ["planned", "produced", "missing", SKIP_NON_FINITE_FORECAST]].tolist() == [240, 240, 0, 0]
    assert sum(math.isnan(r["prediction"]) for r in given) == 24  # the caller's records are as they were


def test_checks_over_held_records_fail_the_days_the_backtest_s_gate_fails(market, tmp_path):
    """The live path checks records already written as skips where a backtest's gate sees the forecasts themselves: the same
    days fail, with the same `detail`, with and without the `finite` and `periods` checks."""
    run(market, save_dir=tmp_path / "plain")
    held = list(read_records(tmp_path / "plain" / "spoiled.jsonl", statuses=None))
    for settings in ({}, {"periods": False}, {"finite": False}):
        checks = ForecastChecks(**settings)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*missing forecasts|.*check_failed|.*failed a check")
            folder = tmp_path / "_".join(["gate", *settings])
            pipeline(checks=checks).run(market, *TEST, horizon=1, save_dir=folder)
        planned = planned_periods("1h", market.index.tz)
        outcome = check_records({"spoiled": held}, checks, planned)

        def shown(records):
            return sorted((r["run_date"], r["hour"], r["status"], r.get("detail")) for r in records)

        assert shown(outcome.records["spoiled"]) == shown(read_records(folder / "spoiled.jsonl", statuses=None))
        failed = [r for r in outcome.records["spoiled"] if r["status"] == CHECK_FAILED]
        assert len(failed) == (0 if settings == {"finite": False} else 24)
        assert outcome.checked == 7
