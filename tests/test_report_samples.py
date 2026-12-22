"""What a report says about its own sample: `day_in_test` after a resume over an earlier start, and the `summary()` warning when
models hold different forecast keys."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.evaluators import MAEEvaluator
from epftoolbox2.exporters import CsvExporter
from epftoolbox2.models import NaiveModel
from epftoolbox2.pipelines import ModelPipeline
from epftoolbox2.results.report import EvaluationReport
from epftoolbox2.results.windows import RunWindows
from tests.forecast_records import forecast_records
from tests.synthetic import make_market_data

FIRST, LATER, END = "2023-02-01", "2023-02-05", "2023-02-10"
UNEQUAL = "These models have different forecast sets"


def pipeline():
    return ModelPipeline().add_model(NaiveModel(predictors=["price_d-1"], name="naive")).add_evaluator(MAEEvaluator())


def days_in_test(report):
    ((_, frame),) = report.iter_details()
    return {(r.run_date, r.day_in_test) for r in frame.itertuples()}


def expected(first, start):
    return {(day.date().isoformat(), (day - pd.Timestamp(first)).days) for day in pd.date_range(start, END)}


def stored_bytes(folder):
    return {p.relative_to(folder): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("save_format", ["jsonl", "parquet"])
def test_a_plain_run_resumed_over_an_earlier_start_counts_day_in_test_from_it(tmp_path, save_format):
    data = make_market_data("2023-01-01", days=45)
    store = tmp_path / "store"
    run = dict(horizon=1, save_dir=str(store), save_format=save_format)
    pipeline().run(data, test_start=LATER, test_end=END, **run)
    resumed = pipeline().run(data, test_start=FIRST, test_end=END, **run)
    before = stored_bytes(store)

    assert days_in_test(resumed) == expected(FIRST, FIRST)
    reported = pipeline().report(save_dir=str(store), test_start=FIRST, test_end=END)
    assert days_in_test(reported) == expected(FIRST, FIRST)
    # a report of a later part counts from its own first day
    part = pipeline().report(save_dir=str(store), test_start=LATER, test_end=END)
    assert days_in_test(part) == expected(LATER, LATER)

    CsvExporter(tmp_path / "out.csv").export(resumed)
    exported = pd.read_csv(tmp_path / "out.csv")
    assert set(zip(exported["run_date"], exported["day_in_test"])) == expected(FIRST, FIRST)

    ref = resumed.refs["naive"]
    frame = ref.frame(["day_in_test"])
    if frame is not None:  # Parquet reads a frame without a dict per record
        assert sorted(frame["day_in_test"]) == sorted(r["day_in_test"] for r in ref.iter_records(cols=["day_in_test"]))
    assert stored_bytes(store) == before


def test_a_run_with_validation_keeps_each_window_counting_from_its_own_start():
    data = make_market_data("2023-01-01", days=45)
    report = pipeline().run(data, validation=(FIRST, "2023-02-04"), test=(LATER, END), horizon=1)
    assert days_in_test(report) == expected(LATER, LATER)
    whole = NaiveModel(predictors=["price_d-1"], name="naive").run(
        data, windows=RunWindows.resolve((FIRST, "2023-02-04"), (LATER, END)), horizon=1
    )
    counts = {(r["run_date"], r["day_in_test"]) for r in whole.iter_records()}
    assert counts == expected(LATER, LATER) | {(f"2023-02-0{d}", d - 1) for d in range(1, 5)}


@pytest.mark.parametrize("window", [None, "test"])
def test_an_aggregated_report_counts_day_in_test_as_its_report_does(window):
    records = forecast_records(1, pd.date_range("2023-01-03", periods=3, freq="D"))
    ref = EvaluationReport({"a": records}, [MAEEvaluator()]).refs["a"]
    ref.test_start, ref.test_end = "2023-01-01", "2023-01-05"  # the first two days gave nothing
    if window:  # a window's ref of a run with validation
        ref.window = window
        ref._results = [{**r, "window": window} for r in records]
    report = EvaluationReport({"a": ref}, [MAEEvaluator()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        daily = report.aggregate("1D", "mean")
    ((_, frame),) = daily.iter_details()
    assert frame["day_in_test"].tolist() == [2, 3, 4]


def report_of(**models):
    return EvaluationReport(models, [MAEEvaluator()])


def messages(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    return [str(w.message) for w in caught if UNEQUAL in str(w.message)]


RUN_DATES = pd.date_range("2023-01-01", periods=40, freq="D")


def test_summary_warns_once_when_a_model_lacks_keys_and_keeps_its_numbers():
    full, short = forecast_records(1, RUN_DATES), forecast_records(2, RUN_DATES)[5:]
    report = report_of(full=full, short=short)
    (message,) = messages(report.summary)
    assert f"full: {len(full)}, short: {len(short)}" in message
    assert "leaderboard(" in message and "compare()" in message
    with pytest.warns(UserWarning, match=UNEQUAL):
        table = report.summary()
    for name, records in (("full", full), ("short", short)):
        mae = np.mean([abs(r["prediction"] - r["actual"]) for r in records])
        assert table.set_index("model").loc[name, "MAE"] == pytest.approx(mae)
    assert len(messages(report.compute_all)) == 1


def test_summary_names_only_the_models_with_the_fewest_forecasts_among_many():
    records = forecast_records(1, RUN_DATES)
    models = {f"m{i:02d}": records for i in range(30)}
    (message,) = messages(report_of(**models, short=records[1:]).summary)
    assert f"short: {len(records) - 1}" in message and "and 21 more" in message
    assert message.count(f": {len(records)}") == 9


def test_summary_warns_on_equal_counts_of_different_keys():
    records = forecast_records(1, RUN_DATES)
    assert messages(report_of(a=records[1:], b=records[:-1]).summary)


def test_summary_warns_when_a_model_has_a_nan_prediction():
    records = forecast_records(1, RUN_DATES)
    holed = json.loads(json.dumps(records))
    holed[3]["prediction"] = float("nan")
    assert messages(report_of(a=records, b=holed).summary)


def test_summary_is_silent_on_the_same_keys():
    records = forecast_records(1, RUN_DATES)
    records[7]["actual"] = float("nan")  # no model can be scored there
    assert not messages(report_of(a=records, b=list(reversed(records))).summary)
    assert not messages(report_of(a=records).summary)
