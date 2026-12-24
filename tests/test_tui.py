"""The TUI's model-side component lists and parameter schemas match the classes they build."""

import inspect

import pytest

from epftoolbox2 import tui
from epftoolbox2.pipelines.model_pipeline import COMPONENT_REGISTRY


@pytest.mark.parametrize("name", tui._MODELS + tui._EVALUATORS + tui._EXPORTERS)
def test_schema_fields_are_constructor_parameters(name):
    registry = {**COMPONENT_REGISTRY["models"], **COMPONENT_REGISTRY["evaluators"], **COMPONENT_REGISTRY["exporters"]}
    assert name in registry
    cls = getattr(__import__(registry[name], fromlist=[name]), name)
    accepted = set(inspect.signature(cls.__init__).parameters) | set(
        inspect.signature(cls.__mro__[1].__init__).parameters
    )
    fields = {f["name"] for f in tui.PARAM_SCHEMAS[name]}
    assert fields <= accepted, fields - accepted


def test_every_registered_evaluator_and_exporter_is_offered():
    assert set(tui._EVALUATORS) == set(COMPONENT_REGISTRY["evaluators"])
    assert set(tui._EXPORTERS) == set(COMPONENT_REGISTRY["exporters"])


def test_rmae_and_csv_exporter_can_be_built(tmp_path):
    rmae = tui._instantiate("rMAEEvaluator", {"base_model": "OLS"})
    assert rmae.base_model == "OLS"
    exporter = tui._instantiate("CsvExporter", {"path": str(tmp_path / "out.csv"), "extra_columns": ["is_holiday"]})
    assert exporter.extra_columns == ["is_holiday"]


def test_new_evaluators_can_be_built():
    dm = tui._instantiate("DMEvaluator", {"benchmark": "OLS", "correction": "none", "reps": 100})
    assert (dm.benchmark, dm.correction, dm.reps) == ("OLS", "none", 100)
    assert tui._instantiate("MCSEvaluator", {"statistic": "max"}).statistic == "max"
    assert tui._instantiate("BiasEvaluator", {}).name == "Bias"
    assert tui._instantiate("EconomicEvaluator", {}).strategy.energy_mwh == 2


def test_the_battery_prompt_builds_the_strategy(monkeypatch):
    class Answer:
        def ask(self):
            return "2, 8, 0.85"

    monkeypatch.setattr(tui.questionary, "text", lambda *args, **kwargs: Answer())
    field = next(f for f in tui.PARAM_SCHEMAS["EconomicEvaluator"] if f["name"] == "strategy")

    strategy = tui._ask_field(field)

    assert (strategy.power_mw, strategy.energy_mwh, strategy.efficiency) == (2, 8, 0.85)
    assert tui._instantiate("EconomicEvaluator", {"strategy": strategy}).strategy is strategy


@pytest.mark.parametrize(("typed", "bounds"), [("0, 1.05", (0.0, 1.05)), (",100", (None, 100.0)), ("", None)])
def test_the_bounds_prompt_reads_either_side_open(monkeypatch, typed, bounds):
    class Answer:
        def ask(self):
            return typed

    monkeypatch.setattr(tui.questionary, "text", lambda *args, **kwargs: Answer())
    field = next(f for f in tui.PARAM_SCHEMAS["OLSModel"] if f["name"] == "bounds")
    assert tui._ask_field(field) == bounds
    if bounds is not None:
        model = tui._instantiate(
            "OLSModel", {"predictors": ["load"], "bounds": bounds, "zero_when": "is_night_d+{horizon}"}
        )
        assert model.bounds == bounds and model.zero_when == "is_night_d+{horizon}"


def test_issue_time_prompt_defaults_to_the_information_set_default(monkeypatch, tmp_path):
    """The wizard offers the same issue time as `InformationSet()`."""
    import pandas as pd

    from epftoolbox2.information_set import InformationSet

    class Stop(Exception):
        pass

    class Answer:
        def __init__(self, value):
            self.value = value

        def ask(self):
            return self.value

    offered = {}

    def text(message, default=""):
        if "Issue time" in message:
            offered["issue_time"] = default
            raise Stop
        return Answer(str(tmp_path) if "CSV" in message else default or "7")

    frame = pd.DataFrame({"price": [1.0]}, index=pd.date_range("2024-01-01", periods=1, freq="h", tz="UTC"))
    monkeypatch.setattr(tui, "_load_data_csv", lambda path: frame)
    monkeypatch.setattr(tui, "_build_component_list", lambda *args, **kwargs: [])
    monkeypatch.setattr(tui, "_ask_date", lambda label, default="": "2024-01-01")
    monkeypatch.setattr(tui, "_ask_freq", lambda: "1h")
    monkeypatch.setattr(tui.questionary, "text", text)
    monkeypatch.setattr(tui.questionary, "confirm", lambda *args, **kwargs: Answer(False))
    monkeypatch.setattr(tui.questionary, "select", lambda *args, **kwargs: Answer("price"))

    with pytest.raises(Stop):
        tui.build_model_pipeline_interactive()

    assert offered["issue_time"] == InformationSet().issue_time == "11:45"


def test_the_resolution_prompt_offers_daily_frames(monkeypatch):
    offered = {}

    class Answer:
        def ask(self):
            return "1D"

    def select(message, choices, default=None):
        offered["choices"] = choices
        return Answer()

    monkeypatch.setattr(tui.questionary, "select", select)
    assert tui._ask_freq() == "1D"
    assert offered["choices"] == ["1h", "15min", "1D"]


def test_the_networks_can_be_built_without_fitting():
    """The TUI's fields build the three networks (no torch needed until they fit)."""
    daily = tui._instantiate("MLPDailyModel", {"predictors": ["price_h05_d-1"], "hidden": [32], "seeds": 2})
    assert (daily.hidden, daily.seeds, daily.output) == ([32], 2, "day")
    hourly = tui._instantiate("MLPHourlyModel", {"predictors": ["price_d-1"], "training_window": 364})
    assert (hourly.output, hourly.training_window) == ("period", 364)
    generic = tui._instantiate(
        "TorchModel", {"module": "epftoolbox2.nets:MLP", "predictors": ["a"], "module_params": {"hidden": [8]}}
    )
    assert generic.module_params == {"hidden": [8]} and generic.refit == "7D"


def test_the_trees_can_be_built_without_their_packages():
    """The TUI's fields build the three tree models (their packages are imported by the first fit)."""
    lgbm = tui._instantiate("LightGBMModel", {"predictors": ["price_d-1", "period"], "threads": 2, "objective": "l2"})
    assert (lgbm.threads, lgbm.objective, lgbm.periods, lgbm.refit) == (2, "l2", "pooled", "7D")
    xgb = tui._instantiate("XGBoostModel", {"predictors": ["price_d-1"], "periods": "each", "device": "cuda"})
    assert (xgb.periods, xgb.device, xgb.name) == ("each", "cuda", "xgb")
    cat = tui._instantiate("CatBoostModel", {"predictors": ["price_d-1"], "iterations": 50})
    assert (cat.iterations, cat.depth, cat.name) == (50, 8, "catboost")


def test_a_run_from_yaml_names_what_was_not_exported(monkeypatch, capsys):
    """The run goes on past an exporter that fails, so the menu must say it: it prints nothing else at the end of a run."""

    class Finished:
        export_errors = [("ExcelExporter('[out].xlsx')", PermissionError(13, "Permission denied"))]

        def run(self):
            return self

    class Answer:
        def ask(self):
            return "experiment.yaml"

    monkeypatch.setattr(tui.questionary, "text", lambda *args, **kwargs: Answer())
    monkeypatch.setattr("epftoolbox2.pipelines.workflow.Workflow.load", lambda path: Finished())
    tui._run_experiment_from_yaml()
    out = " ".join(capsys.readouterr().out.split())
    assert "Not exported: ExcelExporter('[out].xlsx'): PermissionError" in out
