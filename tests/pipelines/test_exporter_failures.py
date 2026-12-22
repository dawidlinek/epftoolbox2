"""An exporter that fails (its workbook is open in Excel) costs neither the other exporters nor the forecasts, and `epf` says so in
its exit code once everything else is done."""

import sys
import warnings

import pytest
import yaml

from epftoolbox2 import cli
from epftoolbox2._frame_csv import save_frame_csv
from epftoolbox2.evaluators import MAEEvaluator
from epftoolbox2.exporters import CsvExporter
from epftoolbox2.exporters.base import Exporter
from epftoolbox2.models import NaiveModel
from epftoolbox2.pipelines import ModelPipeline
from tests.synthetic import make_market_data

DAYS = ("2023-02-01", "2023-02-02")
RUN = {"target": "price", "horizon": 1}


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")


@pytest.fixture(scope="module")
def frame():
    return make_market_data(days=40, noise=5.0, seed=1)


class Broken(Exporter):
    def __init__(self, error, path=None):
        self.error = error
        if path is not None:
            self.path = path

    def export(self, report):
        raise self.error


class Seen(Exporter):
    def __init__(self):
        self.reports = []

    def export(self, report):
        self.reports.append(report)


def pipeline(*exporters):
    made = ModelPipeline().add_model(NaiveModel(["price_d-1"], name="Naive")).add_evaluator(MAEEvaluator())
    for exporter in exporters:
        made.add_exporter(exporter)
    return made


def export_warnings(caught):
    return [w for w in caught if "exporter(s) failed" in str(w.message)]


@pytest.mark.parametrize("call", ["run", "report"])
def test_every_exporter_runs_and_one_warning_names_each_that_failed(frame, tmp_path, call):
    locked = PermissionError(13, "Permission denied", "out.xlsx")
    first, last = Seen(), Seen()
    made = pipeline(first, Broken(locked, path=tmp_path / "out.xlsx"), Broken(RuntimeError("no route")), last)
    if call == "report":
        pipeline().run(frame, *DAYS, save_dir=tmp_path / "results", **RUN)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if call == "run":
            report = made.run(frame, *DAYS, **RUN)  # no save_dir: the report is all there is of the forecasts
        else:
            report = made.report(tmp_path / "results", test_start=DAYS[0], test_end=DAYS[1], horizon=1)

    assert first.reports == [report] and last.reports == [report]
    assert report.forecast_counts()["produced"].tolist() == [48]
    [warning] = export_warnings(caught)
    message = str(warning.message)
    assert warning.filename == __file__, "the warning points at the caller's line"
    assert "2 of 4 exporter(s) failed" in message
    assert "Broken(" in message and "out.xlsx" in message and "PermissionError" in message
    assert "RuntimeError: no route" in message
    assert [error for _, error in report.export_errors] == [locked, made.exporters[2].error]


def test_a_table_an_evaluator_refuses_is_not_called_complete(frame, tmp_path):
    """The evaluators run as an exporter asks for its tables, so what they refuse fails the export: the warning carries their
    message and says that a file already there is not this run's."""

    class Refuses(MAEEvaluator):
        def compute(self, df, **kwargs):
            raise ValueError("these rows are another hour's")

    path = tmp_path / "out.csv"
    path.write_text("an earlier run's")
    made = ModelPipeline().add_model(NaiveModel(["price_d-1"], name="Naive")).add_evaluator(Refuses())
    made.add_exporter(CsvExporter(str(tmp_path / "details.csv"), summary_path=str(path)))
    with pytest.warns(UserWarning, match=r"exporter\(s\) failed") as caught:
        report = made.run(frame, *DAYS, **RUN)
    [message] = [str(w.message) for w in export_warnings(caught)]
    assert (
        "these rows are another hour's" in message
        and "earlier run's" in message
        and "report is complete" not in message
    )
    assert path.read_text() == "an earlier run's" and len(report.export_errors) == 1


def test_a_run_whose_exporters_all_work_says_nothing(frame, tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = pipeline(CsvExporter(str(tmp_path / "out.csv"))).run(frame, *DAYS, **RUN)
    assert not export_warnings(caught) and report.export_errors == []
    assert (tmp_path / "out.csv").exists()


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_ctrl_c_in_an_exporter_still_stops_the_run(frame, stop):
    last = Seen()
    with pytest.raises(stop):
        pipeline(Broken(stop()), last).run(frame, *DAYS, **RUN)
    assert not last.reports


@pytest.fixture
def commands(frame, tmp_path):
    """`epf run`, `epf report` and `epf model` of one experiment whose first of two CSV exports has a directory in its place."""
    data, raw = tmp_path / "data.csv", tmp_path / "raw.csv"
    save_frame_csv(frame, data)
    prices = frame[["price"]].tz_convert("UTC").reset_index(names="datetime")
    prices.assign(datetime=prices["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")).to_csv(raw, index=False)
    blocked = tmp_path / "blocked.csv"
    blocked.mkdir()
    model = {
        "models": [{"class": "NaiveModel", "params": {"predictors": ["price_d-1"], "name": "Naive"}}],
        "evaluators": [{"class": "MAEEvaluator"}],
        "exporters": [
            {"class": "CsvExporter", "params": {"path": str(blocked)}},
            {"class": "CsvExporter", "params": {"path": str(tmp_path / "written.csv")}},
        ],
    }
    window = {"test_start": DAYS[0], "test_end": DAYS[1], **RUN, "save_dir": str(tmp_path / "results")}
    alone, experiment = tmp_path / "model.yaml", tmp_path / "experiment.yaml"
    alone.write_text(yaml.safe_dump(model))
    source = {
        "start": frame.index[0].date().isoformat(),
        "end": "2023-02-05",
        "sources": [{"class": "CsvSource", "params": {"file_path": str(raw)}}],
        "transformers": [
            {"class": "TimezoneTransformer", "params": {"target_tz": "Europe/Warsaw"}},
            {"class": "LagTransformer", "params": {"columns": ["price"], "lags": [1], "freq": "day"}},
        ],
    }
    experiment.write_text(yaml.safe_dump({"data_pipeline": source, "model_pipeline": {**model, **window}}))
    flags = ["--test-start", DAYS[0], "--test-end", DAYS[1], "--horizon", "1", "--save-dir", str(tmp_path / "results")]
    return {
        "run": ["run", str(experiment)],
        "report": ["report", str(experiment)],
        "model": ["model", str(alone), "--data", str(data), *flags],
    }


def exit_code(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["epf", *argv])
    try:
        cli.main()
    except SystemExit as stop:
        return stop.code
    return 0


@pytest.mark.parametrize("command", ["run", "report", "model"])
def test_the_command_exits_1_after_everything_else_is_done(commands, command, tmp_path, monkeypatch, capsys):
    if command == "report":
        assert exit_code(monkeypatch, commands["run"]) == 1
        (tmp_path / "written.csv").unlink()
        capsys.readouterr()
    with pytest.warns(UserWarning, match=r"1 of 2 exporter\(s\) failed"):
        assert exit_code(monkeypatch, commands[command]) == 1
    out = capsys.readouterr().out
    assert "not every exporter" in out and "blocked.csv" in out and "IsADirectoryError" in out
    assert (tmp_path / "written.csv").exists()
    assert (tmp_path / "results" / "naive.jsonl").exists()

    (tmp_path / "blocked.csv").rmdir()  # the cause is gone
    assert exit_code(monkeypatch, commands[command]) == 0
    assert (tmp_path / "blocked.csv").is_file()
