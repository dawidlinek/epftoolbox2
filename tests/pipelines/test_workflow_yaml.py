"""How a workflow YAML and the pipeline files are read: the inline data pipeline settings, keys nothing reads, where relative
paths and `~` lead, empty sections and files, and what `Workflow.run()` sets for its workers."""

import inspect
import os
import re
import sysconfig
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import epftoolbox2
from epftoolbox2 import cli
from epftoolbox2.data.sources import CsvSource
from epftoolbox2.data.transformers import LagTransformer, TimezoneTransformer
from epftoolbox2.data.validators import CoverageValidator
from epftoolbox2.ensembles import AverageEnsemble
from epftoolbox2.exporters import CsvExporter, ExcelExporter
from epftoolbox2.information_set import InformationSet
from epftoolbox2.models import OLSModel
from epftoolbox2.models.foundation import prune_fine_tunes
from epftoolbox2.pipelines import DataPipeline, ModelPipeline, Workflow
from epftoolbox2.pipelines import data_pipeline as data_module
from epftoolbox2.pipelines import model_pipeline as model_module
from epftoolbox2.pipelines import workflow as workflow_module
from epftoolbox2.pipelines._yaml import check_keys
from epftoolbox2.pipelines.data_pipeline import DataValidationError
from epftoolbox2.results.checks import ForecastChecks
from epftoolbox2.results.live import LiveStore
from epftoolbox2.results.parquet_store import compact, convert, verify

ROOT = Path(__file__).resolve().parents[2]
DAYS = {"start": "2023-01-01", "end": "2023-03-31"}


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")


@pytest.fixture
def exp(tmp_path, monkeypatch):
    """The experiment's folder, with `prices.csv` (hourly, UTC) in it; the working directory is another one."""
    folder = tmp_path / "exp"
    folder.mkdir()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    index = pd.date_range("2022-12-31", "2023-04-02", freq="1h", tz="UTC", inclusive="left")
    price = 100 + 20 * np.sin(np.arange(len(index)) * np.pi / 12) + np.random.default_rng(0).normal(0, 5, len(index))
    pd.DataFrame({"datetime": index.strftime("%Y-%m-%d %H:%M:%S"), "price": price}).to_csv(
        folder / "prices.csv", index=False
    )
    return folder


def data_sections(**settings):
    """A data pipeline file's content; `target_tz` is left to the pipeline's `timezone`."""
    return {
        "sources": [{"class": "CsvSource", "params": {"file_path": "prices.csv"}}],
        "transformers": [
            {"class": "TimezoneTransformer", "params": {}},
            {"class": "LagTransformer", "params": {"columns": ["price"], "lags": [1, 7], "freq": "day"}},
        ],
        **settings,
    }


def zoned_sections(**settings):
    """The same with the zone given to its transformer, so that it needs no inline setting."""
    sections = data_sections(**settings)
    sections["transformers"][0]["params"] = {"target_tz": "Europe/Warsaw"}
    return sections


def model_sections(**settings):
    return {
        "models": [
            {
                "class": "OLSModel",
                "params": {"predictors": ["price_d-1", "price_d-7"], "training_window": 30, "name": "OLS"},
            }
        ],
        "evaluators": [{"class": "MAEEvaluator", "params": {}}],
        **settings,
    }


def write(path, config):
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def workflow_yaml(folder, data=None, model=None, name="exp.yaml", **sections):
    """A workflow file: `data` and `model` go into its two pipeline sections next to the run's days."""
    run = {"test_start": "2023-03-01", "test_end": "2023-03-02", "horizon": 1}
    config = {
        "data_pipeline": {**DAYS, **(zoned_sections() if data is None else data)},
        "model_pipeline": {**run, **(model_sections() if model is None else model)},
        **sections,
    }
    return write(folder / name, config)


def coverage(column, minimum=1.0):
    return [{"class": "CoverageValidator", "params": {"columns": [column], "min_coverage": minimum}}]


# --- inline data pipeline settings ---------------------------------------------------------------------------------------------


def frame_of_file(folder, sections):
    return DataPipeline.load(write(folder / "dp.yaml", sections)).run(DAYS["start"], DAYS["end"])


def test_an_inline_data_pipeline_gives_the_frame_of_the_same_pipeline_in_a_file(exp):
    """`timezone` was dropped without a word, so an inline pipeline read its days in UTC: its frame began and ended an hour or two
    off the file's."""
    sections = zoned_sections(
        timezone="Europe/Warsaw", on_invalid="raise", source_validators=coverage("price"), validators=coverage("price")
    )
    inline = Workflow.load(workflow_yaml(exp, sections))
    frame = inline._run_data()
    assert str(frame.index[0]) == "2023-01-01 00:00:00+01:00" and str(frame.index[-1]) == "2023-03-31 23:00:00+02:00"
    pd.testing.assert_frame_equal(frame, frame_of_file(exp, sections))
    pipeline = inline._build_data_pipeline()
    assert (pipeline.timezone, pipeline.on_invalid) == ("Europe/Warsaw", "raise")
    assert [type(v).__name__ for v in pipeline.source_validators] == ["CoverageValidator"]
    # A component that names no zone gets the inline one, as a file's does.
    pd.testing.assert_frame_equal(
        Workflow.load(workflow_yaml(exp, {**sections, "transformers": data_sections()["transformers"]}))._run_data(),
        frame,
    )


def test_an_inline_source_validator_stops_the_run_as_in_a_file(exp):
    sections = data_sections(timezone="Europe/Warsaw", on_invalid="raise", source_validators=coverage("no_such_column"))
    for run in (Workflow.load(workflow_yaml(exp, sections))._run_data, lambda: frame_of_file(exp, sections)):
        with pytest.raises(DataValidationError, match="source_validators.CoverageValidator"):
            run()


def test_an_inline_setting_replaces_the_pipeline_file_s(exp):
    file = data_sections(timezone="Europe/Warsaw", on_invalid="raise", source_validators=coverage("no_such_column"))
    write(exp / "dp.yaml", file)
    kept = Workflow.load(workflow_yaml(exp, {"path": "dp.yaml"}))._build_data_pipeline()
    assert (kept.timezone, kept.on_invalid, len(kept.source_validators)) == ("Europe/Warsaw", "raise", 1)

    given = {"path": "dp.yaml", "timezone": "Europe/Helsinki", "on_invalid": "warn", "source_validators": None}
    replaced = Workflow.load(workflow_yaml(exp, given))
    pipeline = replaced._build_data_pipeline()
    assert (pipeline.timezone, pipeline.on_invalid, pipeline.source_validators) == ("Europe/Helsinki", "warn", [])
    # The file's components inherit the zone given inline, as they would in a file with that zone.
    assert pipeline.transformers[0].market_timezone == "Europe/Helsinki"
    expected = frame_of_file(exp, data_sections(timezone="Europe/Helsinki"))
    pd.testing.assert_frame_equal(replaced._run_data(), expected)


def test_inline_settings_that_disagree_raise_as_in_a_file(exp):
    sections = data_sections(timezone="Europe/Warsaw")
    sections["transformers"][0]["params"] = {"target_tz": "Europe/Berlin"}
    workflow = Workflow.load(workflow_yaml(exp, sections))
    for build in (workflow._build_data_pipeline, lambda: frame_of_file(exp, sections)):
        with pytest.raises(ValueError, match="does not match TimezoneTransformer.target_tz"):
            build()
    with pytest.raises(ValueError, match="on_invalid must be one of"):
        Workflow.load(workflow_yaml(exp, data_sections(on_invalid="stop")))._build_data_pipeline()


def test_inline_data_settings_survive_a_save(exp):
    sections = data_sections(
        timezone="Europe/Warsaw", on_invalid="raise", source_validators=coverage("price"), validators=coverage("price")
    )
    workflow = Workflow.load(workflow_yaml(exp, sections))
    workflow.save(exp / "copy.yaml")
    written = yaml.safe_load((exp / "copy.yaml").read_text())["data_pipeline"]
    assert {key: written[key] for key in sections} == sections
    pd.testing.assert_frame_equal(Workflow.load(exp / "copy.yaml")._run_data(), workflow._run_data())


# --- keys nothing reads --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "section, key, meant",
    [
        (None, "enviroment", "environment"),
        ("environment", "max_process", "max_processes"),
        ("data_pipeline", "time_zone", "timezone"),
        ("data_pipeline", "source_validator", "source_validators"),
        ("model_pipeline", "evaluator", "evaluators"),
        ("model_pipeline", "horizons_", "horizons"),
        ("model_pipeline", "savedir", "save_dir"),
    ],
)
def test_an_unknown_key_of_a_workflow_is_refused_with_the_closest_one(exp, capsys, section, key, meant):
    path = workflow_yaml(exp, environment={"max_processes": 1})
    config = yaml.safe_load(path.read_text())
    (config if section is None else config[section])[key] = None
    write(path, config)
    said = f"{section or 'Workflow'}: unknown key(s) {key!r} (did you mean {meant!r}?)"
    with pytest.raises(ValueError, match=re.escape(said)):
        Workflow.load(path)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["validate", str(path)])
    assert stopped.value.code == 1 and said in capsys.readouterr().out


@pytest.mark.parametrize(
    "pipeline, sections, key, meant",
    [
        (DataPipeline, data_sections(), "time_zone", "timezone"),
        (ModelPipeline, model_sections(), "exporter", "exporters"),
    ],
    ids=["data", "model"],
)
def test_an_unknown_key_of_a_pipeline_file_is_refused(exp, capsys, pipeline, sections, key, meant):
    path = write(exp / "pipeline.yaml", {**sections, key: [], 7: 1})
    said = f"{pipeline.__name__}: unknown key(s) {key!r} (did you mean {meant!r}?), 7; the keys are ["
    with pytest.raises(ValueError, match=re.escape(said)):
        pipeline.load(path)
    # Through the workflow that names the file, too.
    workflow = workflow_yaml(exp, **{"data" if pipeline is DataPipeline else "model": {"path": "pipeline.yaml"}})
    for file in (path, workflow):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["validate", str(file)])
        assert stopped.value.code == 1 and said in capsys.readouterr().out


# Every parameter of a workflow away from its default (`model_horizon` and the `model_test_*` days have their twin here).
EVERY_SETTING = {
    "data_start": "2023-01-01",
    "data_end": "2023-03-31",
    "data_pipeline": "dp.yaml",
    "model_pipeline": "mp.yaml",
    "data_cache": True,
    "model_target": "load",
    "model_horizons": [1, 3],
    "model_freq": "15min",
    "model_forecast_only": True,
    "max_processes": 2,
    "threads_per_process": 3,
    "cache_path": "/tmp/cache",
    "model_index": 1,
    "model_allow_manifest_mismatch": True,
    "model_require_manifest": True,
    "model_validation": ["2023-02-01", "2023-02-28"],
    "model_test": ["2023-03-01", "2023-03-31"],
    "models_per_task": 4,
    "model_issue_days": ["friday"],
    "model_save_format": "parquet",
    "model_save_coefficients": False,
    "model_save_weights": True,
    "live": {"save_dir": "live"},
}
TWINS = {
    "model_horizon": {"model_horizon": 2, "model_horizons": None},
    "model_test_start": {"model_test_start": "2023-03-01", "model_test_end": "2023-03-31", "model_test": None},
    "model_save_dir": {"model_save_dir": "results", "model_forecast_only": False},
}


def test_every_setting_a_workflow_saves_is_loaded_and_every_known_key_is_one(tmp_path):
    """A new parameter goes into the key table (`_SECTION_KEYS`) and here, or `load` would refuse what `save` wrote."""
    parameters = set(inspect.signature(Workflow.__init__).parameters) - {"self"}
    assert parameters == {*EVERY_SETTING, *TWINS, "model_test_end"}
    written = {section: set() for section in workflow_module._SECTION_KEYS}
    for changed in ({}, *TWINS.values()):
        workflow = Workflow(**{**EVERY_SETTING, **changed})
        workflow.save(tmp_path / "wf.yaml")
        assert Workflow.load(tmp_path / "wf.yaml").to_dict() == workflow.to_dict()
        for section, keys in yaml.safe_load((tmp_path / "wf.yaml").read_text()).items():
            written.setdefault(section, set()).update(keys)
    assert set(written) == set(workflow_module._TOP_LEVEL_KEYS)
    assert written["environment"] == set(workflow_module._SECTION_KEYS["environment"])
    inline = {"data_pipeline": data_module.PIPELINE_KEYS, "model_pipeline": model_module.PIPELINE_KEYS}
    for section, keys in inline.items():
        assert written[section] | set(keys) == set(workflow_module._SECTION_KEYS[section])


def test_the_pipelines_save_exactly_the_keys_they_load():
    assert set(DataPipeline().to_dict()) == set(data_module.PIPELINE_KEYS)
    pipeline = ModelPipeline(
        information_set=InformationSet("11:45"), availability="warn", engine="on", checks=ForecastChecks()
    ).add_model(OLSModel(["price_d-1"], name="OLS"))
    pipeline.add_ensemble(AverageEnsemble(["OLS"], name="Average"))
    assert set(pipeline.to_dict()) == set(model_module.PIPELINE_KEYS)


def yaml_blocks():
    """`(where, mapping)` of every YAML mapping in the docs, README, `epf init`'s templates and the shipped files. A block with
    `...` for what is left out isn't YAML, and one that is a list is a component's or an alert's."""
    pages = [ROOT / "README.md", *sorted((ROOT / "docs" / "src" / "content" / "docs").rglob("*.md*"))]
    texts = [
        (f"{page.relative_to(ROOT)} #{number}", textwrap.dedent(block[2]))
        for page in pages
        for number, block in enumerate(
            re.finditer(r"^([ \t]*)```ya?ml[^\n]*\n(.*?)^\1```", page.read_text(encoding="utf-8"), re.S | re.M)
        )
    ]
    texts += [(path.name, path.read_text()) for path in sorted(ROOT.glob("*.yaml"))]
    texts += [(name, getattr(cli, name)) for name in vars(cli) if name.endswith("_TEMPLATE")]
    for where, text in texts:
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError:
            continue
        if isinstance(loaded, dict):
            yield where, loaded


def test_every_yaml_in_the_repository_has_known_keys_only():
    seen = 0
    for where, config in yaml_blocks():
        if set(config) & set(workflow_module._TOP_LEVEL_KEYS):
            check_keys(config, workflow_module._TOP_LEVEL_KEYS, where)
            for section, keys in workflow_module._SECTION_KEYS.items():
                check_keys(config.get(section) or {}, keys, f"{where}: {section}")
        elif set(config) & set(data_module.PIPELINE_KEYS):
            check_keys(config, data_module.PIPELINE_KEYS, where)
        else:
            check_keys(config, model_module.PIPELINE_KEYS, where)
        seen += 1
    assert seen >= 25


# --- relative paths ------------------------------------------------------------------------------------------------------------


def test_an_inline_exporter_and_the_file_cache_write_next_to_the_workflow_yaml(exp):
    exporters = [
        {"class": "CsvExporter", "params": {"path": "out/forecasts.csv", "summary_path": "out/summary.csv"}},
        {"class": "ExcelExporter", "params": {"path": "report.xlsx", "sheets": ["summary"]}},
        {"class": "TerminalExporter", "params": {"show": ["summary"]}},
    ]
    data = zoned_sections(cache="cache/data.parquet")
    Workflow.load(workflow_yaml(exp, data, model_sections(exporters=exporters))).run()
    for name in ("out/forecasts.csv", "out/summary.csv", "report.xlsx", "cache/data.parquet"):
        assert (exp / name).is_file(), name
    assert list(Path.cwd().iterdir()) == []  # nothing in the working directory


def test_an_exporter_of_a_pipeline_file_writes_next_to_that_file(exp):
    (exp / "configs").mkdir()
    exporters = [{"class": "CsvExporter", "params": {"path": "../out/forecasts.csv"}}]
    write(exp / "configs" / "mp.yaml", model_sections(exporters=exporters))
    Workflow.load(workflow_yaml(exp, model={"path": "configs/mp.yaml"})).run()
    assert (exp / "out" / "forecasts.csv").is_file()
    assert list(Path.cwd().iterdir()) == []


def test_exporter_paths_of_a_yaml_expand_variables_and_home(exp, monkeypatch):
    monkeypatch.setenv("HOME", str(exp / "home"))
    monkeypatch.setenv("USERPROFILE", str(exp / "home"))
    monkeypatch.setenv("EPF_OUT", str(exp / "scratch"))
    monkeypatch.setenv("EPF_RUN", "run1")
    paths = ["~/a.csv", "$EPF_OUT/b.csv", "${EPF_RUN}/c.csv", str(exp / "abs" / "d.csv")]
    exporters = [{"class": "CsvExporter", "params": {"path": path}} for path in paths]
    pipeline = ModelPipeline.load(write(exp / "mp.yaml", model_sections(exporters=exporters)))
    expected = [exp / "home" / "a.csv", exp / "scratch" / "b.csv", exp / "run1" / "c.csv", exp / "abs" / "d.csv"]
    assert [exporter.path for exporter in pipeline.exporters] == expected
    pipeline.save(exp / "copy.yaml")
    written = yaml.safe_load((exp / "copy.yaml").read_text())["exporters"]
    assert [exporter["params"]["path"] for exporter in written] == paths


def test_a_saved_exporter_writes_where_the_pipeline_it_was_saved_from_does(exp, monkeypatch):
    """An exporter built in Python writes from the working directory, as before; a file saved elsewhere still names that place."""
    monkeypatch.chdir(exp)
    (exp / "configs").mkdir()
    built = ModelPipeline().add_exporter(CsvExporter("out.csv")).add_exporter(ExcelExporter("x/report.xlsx"))
    assert [str(exporter.path) for exporter in built.exporters] == ["out.csv", str(Path("x/report.xlsx"))]
    assert built.to_dict()["exporters"][0]["params"]["path"] == "out.csv"
    built.save(exp / "here.yaml")
    built.save(exp / "configs" / "there.yaml")
    assert "path: out.csv" in (exp / "here.yaml").read_text()
    assert "path: ../out.csv" in (exp / "configs" / "there.yaml").read_text()
    for name in ("here.yaml", "configs/there.yaml"):
        loaded = ModelPipeline.load(exp / name)
        assert [e.path.resolve() for e in loaded.exporters] == [exp / "out.csv", exp / "x" / "report.xlsx"]
        # And the loaded one, saved in either folder, still names them, relative to the file it is in.
        loaded.save(exp / "configs" / "again.yaml")
        assert "path: ../out.csv" in (exp / "configs" / "again.yaml").read_text()
        loaded.exporters[0].path = Path("other.csv")  # set after the load: of the working directory
        loaded.save(exp / "configs" / "again.yaml")
        assert "path: ../other.csv" in (exp / "configs" / "again.yaml").read_text()


@pytest.mark.parametrize(
    "cache, holds",
    [
        ("cache/data.parquet", "cache/data.parquet"),
        ("cache.d/", "cache.d/data_*.parquet"),  # the trailing slash makes a name with a dot a directory
        ("$EPF_CACHE/data.csv", "runs/data.csv"),
        ("~/data.csv", "home/data.csv"),
    ],
)
@pytest.mark.parametrize("key", ["data_pipeline.cache", "environment.cache_path"])
def test_a_relative_cache_path_is_the_yaml_s(exp, monkeypatch, key, cache, holds):
    monkeypatch.setenv("EPF_CACHE", "runs")
    monkeypatch.setenv("HOME", str(exp / "home"))
    monkeypatch.setenv("USERPROFILE", str(exp / "home"))
    data = zoned_sections()
    if key == "data_pipeline.cache":
        path = workflow_yaml(exp, {**data, "cache": cache})
    else:
        path = workflow_yaml(exp, {**data, "cache": True}, environment={"cache_path": cache})
    workflow = Workflow.load(path)
    workflow._run_data()
    assert len(list(exp.glob(holds))) == 1
    assert list(Path.cwd().iterdir()) == []
    section, name = key.split(".")
    assert workflow.to_dict()[section][name] == cache  # saved as written
    assert Path(workflow._live_cache()) == Path(workflow._cache()) and Path(workflow._cache()).is_relative_to(exp)


def test_a_cache_that_is_no_path_and_a_workflow_built_in_python_keep_their_folder(exp):
    loaded = Workflow.load(workflow_yaml(exp, data_sections(cache=True)))
    assert loaded._cache() is True  # `.cache/sources` of the working directory
    assert Workflow.load(workflow_yaml(exp))._cache() is False
    assert Workflow(**DAYS_ARGUMENTS, data_cache="cache/data.parquet")._cache() == "cache/data.parquet"
    unset = Workflow.load(workflow_yaml(exp, data_sections(cache="$EPF_NOT_SET/data.parquet")))
    with pytest.raises(ValueError, match="environment variables that are not set: EPF_NOT_SET"):
        unset._run_data()


DAYS_ARGUMENTS = {"data_start": DAYS["start"], "data_end": DAYS["end"]}


# --- ~ in save_dir -------------------------------------------------------------------------------------------------------------


@pytest.fixture
def home(exp, monkeypatch):
    monkeypatch.setenv("HOME", str(exp / "home"))
    monkeypatch.setenv("USERPROFILE", str(exp / "home"))
    return exp / "home"


@pytest.fixture
def frame(exp):
    pipeline = DataPipeline(
        sources=[CsvSource(str(exp / "prices.csv"))],
        transformers=[TimezoneTransformer(), LagTransformer(columns=["price"], lags=[1, 7], freq="day")],
        validators=[CoverageValidator(columns=["price"])],
        timezone="Europe/Warsaw",
    )
    return pipeline.run(DAYS["start"], DAYS["end"])


def ols(**settings):
    return ModelPipeline(**settings).add_model(OLSModel(["price_d-1", "price_d-7"], training_window=30, name="OLS"))


@pytest.mark.parametrize("kind", [str, Path])
def test_a_save_dir_in_the_home_directory_is_there(home, frame, kind):
    days = {"test_start": "2023-03-01", "test_end": "2023-03-02", "horizon": 1}
    ran = ols().run(frame, save_dir=kind("~/runs"), **days)
    assert (home / "runs" / "ols.jsonl").is_file()
    reported = ols().report(kind("~/runs"), **days)
    pd.testing.assert_frame_equal(reported.predictions(), ran.predictions())
    ols().run({"PL": frame}, save_dir=kind("~/zones"), **days)
    assert (home / "zones" / "PL" / "ols.jsonl").is_file()
    assert list(ols().report(kind("~/zones"), **days).zones) == ["PL"]
    assert list(Path.cwd().iterdir()) == []


def test_the_live_calls_read_a_home_save_dir(home, frame):
    pipeline = ols(issue_time="11:45", issue_timezone="Europe/Warsaw", availability="none")
    assert pipeline.refit(frame, "~/live", issue="2023-03-07", horizon=1).fitted
    result = pipeline.forecast(frame, "2023-03-07", "~/live", horizon=1)
    assert result.revision == 1 and LiveStore(home / "live").is_live()
    with pytest.raises(Exception, match="is a live directory"):
        pipeline.run(frame, "2023-03-01", "2023-03-02", horizon=1, save_dir="~/live")
    assert list(Path.cwd().iterdir()) == []


def test_what_works_on_a_results_directory_finds_it_in_the_home_directory(home, frame):
    ols().run(frame, "2023-03-01", "2023-03-02", horizon=1, save_dir="~/runs")
    assert convert("~/runs", "parquet") == [("ols", 48)]
    assert verify("~/runs") == [] and list(compact("~/runs")) == ["ols"]
    with pytest.raises(ValueError, match=re.escape(str(home / "runs" / "ols.manifest.json"))):
        prune_fine_tunes("~/runs", "OLS")  # finds the run's manifest, which names no fine-tune


def test_a_workflow_s_save_dir_and_pipeline_paths_expand_home(exp, home):
    home.mkdir()
    write(home / "mp.yaml", model_sections())
    Workflow.load(workflow_yaml(exp, model={"path": "~/mp.yaml", "save_dir": "~/runs"})).run()
    assert (home / "runs" / "ols.jsonl").is_file() and not (exp / "~").exists()


# --- empty sections and files --------------------------------------------------------------------------------------------------


def test_a_null_section_is_empty(exp):
    workflow = Workflow.load(workflow_yaml(exp, environment=None))
    assert workflow.max_processes is None and len(workflow.run().predictions()) == 48

    empty = {"models": None, "ensembles": None, "evaluators": None, "exporters": None}
    pipelines = [
        Workflow.load(workflow_yaml(exp, model=empty))._build_model_pipeline(),
        ModelPipeline.load(write(exp / "mp.yaml", {**empty, "information_set": None, "engine": None, "checks": None})),
    ]
    for pipeline in pipelines:
        assert [pipeline.models, pipeline.ensembles, pipeline.evaluators, pipeline.exporters] == [[], [], [], []]
        with pytest.raises(ValueError, match="At least one model is required"):
            pipeline.run(pd.DataFrame())
    write(exp / "mp.yaml", model_sections(exporters=[{"class": "TerminalExporter"}]))
    kept = Workflow.load(workflow_yaml(exp, model={"path": "mp.yaml", "exporters": None}))._build_model_pipeline()
    assert kept.exporters == [] and len(kept.models) == 1  # as an inline list replaces the file's

    sources = Workflow.load(workflow_yaml(exp, {"sources": None, "transformers": None, "validators": None}))
    with pytest.raises(ValueError, match="At least one data source is required"):
        sources._run_data()


@pytest.mark.parametrize("content, said", [("", "is empty"), ("# only a comment\n", "is empty"), ("- a\n", "a list")])
@pytest.mark.parametrize("loads", [DataPipeline, ModelPipeline, Workflow])
def test_an_empty_file_is_named(tmp_path, loads, content, said):
    path = tmp_path / "x.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match=f"the {loads.__name__} file .*x.yaml .*{said}"):
        loads.load(path)


def test_the_cli_names_the_empty_pipeline_file_of_a_workflow(exp, capsys):
    (exp / "mp.yaml").write_text("")
    with pytest.raises(SystemExit) as stopped:
        cli.main(["run", str(workflow_yaml(exp, model={"path": "mp.yaml"}))])
    assert stopped.value.code == 1
    assert "exp.yaml: the ModelPipeline file" in (said := capsys.readouterr().err) and "mp.yaml is empty" in said


def test_a_section_that_is_no_mapping_is_named(exp):
    path = exp / "exp.yaml"
    path.write_text("data_pipeline: dp.yaml\nmodel_pipeline: mp.yaml\n")
    with pytest.raises(ValueError, match="data_pipeline: is a mapping of keys to values, got 'dp.yaml'"):
        Workflow.load(path)


# --- the GIL -------------------------------------------------------------------------------------------------------------------


@pytest.fixture(params=[True, False], ids=["free-threaded", "standard"])
def free_threaded(request, monkeypatch):
    """The interpreter's build, as `sysconfig` tells it, with its GIL on."""
    real = sysconfig.get_config_var
    monkeypatch.setattr(
        sysconfig, "get_config_var", lambda name: int(request.param) if name == "Py_GIL_DISABLED" else real(name)
    )
    monkeypatch.setattr("sys._is_gil_enabled", lambda: True, raising=False)
    return request.param


def test_only_a_free_threaded_build_is_told_to_turn_its_gil_off(exp, free_threaded, monkeypatch):
    """A standard 3.13+ refuses to start with `PYTHON_GIL=0`: a spawned worker, or any Python started later, died."""
    monkeypatch.delenv("PYTHON_GIL", raising=False)
    Workflow.load(workflow_yaml(exp)).run()
    assert os.environ.get("PYTHON_GIL") == ("0" if free_threaded else None)
    assert os.environ["OMP_NUM_THREADS"] == "1"


def test_verify_gives_the_gil_advice_to_a_free_threaded_build_alone(free_threaded, monkeypatch, capsys):
    monkeypatch.setattr("multiprocessing.cpu_count", lambda: 8)
    epftoolbox2.verify()
    said = capsys.readouterr().out
    assert ("PYTHON_GIL" in said) == ("Performance Tip" in said) == free_threaded
    assert ("standard Python build" in said) == (not free_threaded)
