"""What a run can't start from is named: a frame without rows, and a `MAX_PROCESSES` or `THREADS_PER_PROCESS` that is no count."""

import pytest

from epftoolbox2.models import HistGBModel, NaiveModel, OLSModel, PooledModel
from epftoolbox2.pipelines import ModelPipeline
from tests.synthetic import PREDICTORS, make_market_data

DAYS = ("2023-02-15", "2023-02-16")
RUN = {"target": "price", "horizon": 1}


@pytest.fixture(scope="module")
def frame():
    return make_market_data(days=60, noise=5.0, seed=1)


def of_ctx(ctx):
    return PREDICTORS


MODELS = {
    "fixed list": lambda: OLSModel(PREDICTORS, training_window=20, name="M"),
    "refit": lambda: OLSModel(PREDICTORS, training_window=20, refit="7D", name="M"),
    "expanding": lambda: OLSModel(PREDICTORS, training_window="expanding", name="M"),
    "function of ctx": lambda: OLSModel(of_ctx, training_window=20, name="M"),
    "naive": lambda: NaiveModel(["price_d-1"], name="M"),
    "trees": lambda: HistGBModel(PREDICTORS, training_window=20, name="M"),
}


def pipeline(model):
    return ModelPipeline(issue_time="10:30", issue_timezone="Europe/Warsaw", availability="none").add_model(model)


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_a_frame_without_rows_is_refused_as_that(frame, tmp_path, make):
    empty = frame.iloc[:0]
    for call in (
        lambda: pipeline(make()).run(empty, *DAYS, save_dir=tmp_path / "results", **RUN),
        lambda: pipeline(make()).run(empty, *DAYS, forecast_only=True, **RUN),
        lambda: pipeline(make()).forecast(empty, issue=DAYS[0], **RUN),
        lambda: make().run(empty, *DAYS, **RUN),
    ):
        with pytest.raises(ValueError, match="The data has no rows"):
            call()
    assert not list(tmp_path.rglob("*.jsonl"))


POOLS = {
    "engine": lambda frame: pipeline(MODELS["fixed list"]()).run(frame, *DAYS, **RUN),
    "model path": lambda frame: MODELS["fixed list"]().run(frame, *DAYS, **RUN),
    "trees": lambda frame: MODELS["trees"]().run(frame, *DAYS, **RUN),
    "pooled zones": lambda frame: (
        ModelPipeline()
        .add_model(PooledModel(MODELS["fixed list"](), name="P"))
        .run({"A": frame, "B": frame}, *DAYS, **RUN)
    ),
}


@pytest.mark.parametrize("run", POOLS.values(), ids=POOLS)
@pytest.mark.parametrize("name", ["MAX_PROCESSES", "THREADS_PER_PROCESS"])
@pytest.mark.parametrize("value", ["0", "-2", "abc", "2.5"])
def test_a_count_that_is_none_names_its_variable(frame, monkeypatch, run, name, value):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv(name, value)
    with pytest.raises(
        ValueError, match=rf"environment variable {name} must be a whole number of at least 1, got '{value}'"
    ):
        run(frame)


def test_an_empty_variable_is_an_unset_one(monkeypatch):
    model = MODELS["fixed list"]()
    monkeypatch.delenv("MAX_PROCESSES", raising=False)
    monkeypatch.delenv("THREADS_PER_PROCESS", raising=False)
    default = model._executor_config()
    monkeypatch.setenv("MAX_PROCESSES", "")
    monkeypatch.setenv("THREADS_PER_PROCESS", " ")
    assert model._executor_config() == default
    monkeypatch.setenv("MAX_PROCESSES", " 3 ")
    monkeypatch.setenv("THREADS_PER_PROCESS", "2")
    assert model._executor_config() == (2, 3)
