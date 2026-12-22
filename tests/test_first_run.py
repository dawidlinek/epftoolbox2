"""What a new user meets first: the `epf init` templates, `epf --version`, and the one-line messages of the CLI."""

import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import epftoolbox2
from epftoolbox2 import cli
from epftoolbox2._extras import EXTRAS, MissingExtraError
from epftoolbox2._progress import one_bar, run_progress, step
from epftoolbox2.models import LightGBMModel, OLSModel, PooledModel, T0Model, TabPFNModel
from epftoolbox2.pipelines import ModelPipeline
from tests.synthetic import make_market_data


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")


def write_prices(path):
    """Hourly prices with UTC offsets, over the start of the experiment template's data period."""
    index = pd.date_range("2021-12-31", "2023-02-01", freq="1h", tz="UTC", inclusive="left", name="datetime")
    price = (
        100 + 20 * np.sin(np.arange(len(index)) * 2 * np.pi / 24) + np.random.default_rng(0).normal(0, 5, len(index))
    )
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame({"price": price}, index=index).to_csv(path)


def exit_of(argv):
    """The exit code of `epf argv`: 0 when the command returns."""
    try:
        return cli.main(argv) or 0
    except SystemExit as exc:
        return exc.code


def test_the_init_templates_run_from_data_to_verify(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert exit_of(["init"]) == 0
    write_prices(tmp_path / "data" / "prices.csv")
    for name in ("data_pipeline.yaml", "model_pipeline.yaml", "experiment.yaml"):
        assert exit_of(["validate", name]) == 0

    assert (
        exit_of(["data", "data_pipeline.yaml", "--start", "2022-01-01", "--end", "2023-01-20", "--output", "d.csv"])
        == 0
    )
    days = ["--test-start", "2023-01-10", "--test-end", "2023-01-11"]
    assert (
        exit_of(["model", "model_pipeline.yaml", "--data", "d.csv", *days, "--horizon", "2", "--save-dir", "out"]) == 0
    )
    assert len((tmp_path / "out" / "ols.jsonl").read_text().splitlines()) == 2 * 2 * 24  # days x horizons x hours
    issue = ["--issue-time", "11:45", "--issue-timezone", "Europe/Warsaw"]
    capsys.readouterr()
    assert exit_of(["verify", "model_pipeline.yaml", "--data", "d.csv", *days, "--days", "2", *issue]) == 0
    out = capsys.readouterr().out
    assert "Verification passed." in out
    # One progress line for the whole verification, none for the runs inside it.
    assert [line.split()[0] for line in out.splitlines() if "%" in line] == ["verify"]

    experiment = yaml.safe_load((tmp_path / "experiment.yaml").read_text())
    experiment["data_pipeline"]["end"] = "2023-01-20"
    experiment["model_pipeline"].update(test_start="2023-01-10", test_end="2023-01-11", horizon=2)
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(experiment))
    assert exit_of(["run", "experiment.yaml"]) == 0
    assert "96" in capsys.readouterr().out  # the forecasts column of the terminal report


def test_validate_on_fresh_templates_says_which_file_to_provide(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    exit_of(["init"])
    assert "data/prices.csv" in capsys.readouterr().out
    for name in ("data_pipeline.yaml", "experiment.yaml"):
        assert exit_of(["validate", name]) == 1
        said = capsys.readouterr().out.splitlines()[-1]  # after the log line of the file read before the CSV's
        assert said.startswith("Validation failed:") and "prices.csv" in said and "Put your data in that file" in said
    assert exit_of(["validate", "model_pipeline.yaml"]) == 0


def test_version(capsys):
    assert exit_of(["--version"]) == 0
    assert capsys.readouterr().out == f"epf {epftoolbox2.__version__}\n"


@pytest.mark.parametrize(
    "argv",
    [
        ["model", "{}", "--data", "d.csv", "--test-start", "2023-01-10", "--test-end", "2023-01-11"],
        ["data", "{}", "--start", "2022-01-01", "--end", "2022-02-01", "--output", "o.csv"],
        ["run", "{}"],
        ["report", "{}"],
        ["array", "{}"],
        ["validate", "{}"],
    ],
    ids=lambda argv: argv[0],
)
@pytest.mark.parametrize(
    "content, said",
    [(None, "not found"), ("a: [1\n", "not valid YAML"), ("", "mapping|Empty or invalid")],
    ids=["missing", "broken", "empty"],
)
def test_a_missing_or_broken_yaml_is_one_line(tmp_path, monkeypatch, capsys, argv, content, said):
    monkeypatch.chdir(tmp_path)
    pd.DataFrame({"datetime": ["2023-01-01T00:00:00+00:00"], "price": [1.0]}).to_csv("d.csv", index=False)
    if content is not None:
        (tmp_path / "x.yaml").write_text(content)
    assert exit_of([part.format("x.yaml") for part in argv]) == 1
    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert any(word in text for word in said.split("|"))
    assert "Traceback" not in text and len([line for line in text.splitlines() if line and "INFO" not in line]) == 1


def test_without_a_terminal_the_wizard_is_not_started(monkeypatch, capsys):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr("epftoolbox2.tui.run_interactive", lambda: pytest.fail("the wizard started"))
    assert exit_of([]) == 2
    error = capsys.readouterr().err
    assert "needs a terminal" in error and len(error.splitlines()) == 1


def hide(monkeypatch, extra):
    """Make the modules of `extra` not found, as where it isn't installed."""
    import importlib.util

    hidden, real = set(EXTRAS[extra]), importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name.split(".")[0] in hidden else real(name, *a)
    )


@pytest.mark.parametrize("cls, extra", [(LightGBMModel, "lightgbm"), (T0Model, "t0"), (TabPFNModel, "tabpfn")])
def test_a_direct_run_names_the_missing_extra_before_any_work(monkeypatch, tmp_path, cls, extra):
    """Its own extra, in this process: not the trainer's [torch], not the missing weights, not from a pool."""
    monkeypatch.setenv("EPFTOOLBOX2_WEIGHTS_DIR", str(tmp_path))
    hide(monkeypatch, extra)
    monkeypatch.setattr("epftoolbox2.models.base.ProcessPoolExecutor", lambda *a, **k: pytest.fail("a pool started"))
    data = make_market_data(start="2023-01-01", days=60)
    model = cls(name="m") if cls is T0Model else cls(["price_d-1"], training_window=28, name="m")
    with pytest.raises(MissingExtraError) as raised:
        model.run(data, test_start="2023-02-20", test_end="2023-02-21", horizon=1)
    assert raised.value.extra == extra
    assert f"pip install 'epftoolbox2[{extra}]'" in str(raised.value)


def test_epf_model_prints_a_missing_extra_without_a_traceback(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    ModelPipeline().add_model(OLSModel(["price_d-1"], name="ols")).add_model(
        LightGBMModel(["price_d-1"], name="gbm")
    ).save("mp.yaml")
    pd.DataFrame({"datetime": ["2023-01-01T00:00:00+00:00"], "price": [1.0]}).to_csv("d.csv", index=False)
    hide(monkeypatch, "lightgbm")
    days = ["--test-start", "2023-01-10", "--test-end", "2023-01-11"]
    assert exit_of(["model", "mp.yaml", "--data", "d.csv", "--tz", "UTC", *days]) == 1
    captured = capsys.readouterr()
    assert "pip install 'epftoolbox2[lightgbm]'" in captured.out and "Traceback" not in captured.out + captured.err


def test_a_pooled_model_says_in_plain_words_what_it_does_not_support():
    with pytest.raises(ValueError, match="PooledModel doesn't support a list of training windows"):
        PooledModel(OLSModel(["price_d-1"], training_window=[28, 56]))


def test_the_source_distribution_leaves_out_the_repository_tooling():
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    excluded = pyproject["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"]
    assert {"/.claude", "/CLAUDE.md", "/.github"} <= set(excluded)
    assert not {"/tests", "/docs"} & set(excluded)


def test_the_bars_inside_one_bar_print_nothing_to_a_pipe(capsys):
    with one_bar("verify", 2):
        for _ in range(2):
            with run_progress() as progress:
                progress.add_task("a run", total=1)
            step()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("verify")
