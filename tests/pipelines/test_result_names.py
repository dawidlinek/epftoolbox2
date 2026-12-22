"""A model's or ensemble's name names its files in `save_dir`: one that is a path is refused before anything is fitted or written,
and only where there is a `save_dir`."""

import pytest
import yaml

from epftoolbox2.clock import FakeClock, use_clock
from epftoolbox2.ensembles import AverageEnsemble
from epftoolbox2.information_set import InformationSet
from epftoolbox2.models import NaiveModel, OLSModel
from epftoolbox2.pipelines import DataPipeline, ModelPipeline, Workflow
from epftoolbox2.pipelines.model_pipeline import _names_a_file
from tests.synthetic import PREDICTORS, make_market_data

DAYS = ("2023-02-01", "2023-02-02")
RUN = {"target": "price", "horizon": 1}
PATHS = ["../x", "a/b", "/nowhere/x", "a\\b", "..", ".", ""]


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")


@pytest.fixture(scope="module")
def frame():
    return make_market_data(days=40, noise=5.0, seed=1)


def pipeline(model="A", ensemble="Avg", **options):
    made = ModelPipeline(**options)
    made.add_model(NaiveModel(["price_d-1"], name=model)).add_model(NaiveModel(["load_d+1"], name="B"))
    return made.add_ensemble(AverageEnsemble([model, "B"], name=ensemble))


@pytest.mark.parametrize(
    "what, name", [*(("model", name) for name in PATHS), *(("ensemble", name) for name in PATHS if name)]
)
def test_a_name_that_is_a_path_is_refused_with_a_save_dir_and_writes_nothing(frame, tmp_path, what, name):
    save_dir = tmp_path / "results"
    made = pipeline(**{what: name})
    calls = {
        "run": lambda: made.run(frame, *DAYS, save_dir=save_dir, **RUN),
        "zones": lambda: made.run({"PL": frame}, *DAYS, save_dir=save_dir, **RUN),
        "report": lambda: made.report(save_dir, test_start=DAYS[0], test_end=DAYS[1], horizon=1),
        "forecast": lambda: made.forecast(frame, issue=DAYS[0], save_dir=save_dir, **RUN),
        "refit": lambda: made.refit(frame, save_dir, issue=DAYS[0], **RUN),
    }
    for call in calls.values():
        with pytest.raises(ValueError, match="names name the results files of save_dir") as refused:
            call()
        assert repr(name) in str(refused.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", PATHS)
def test_the_same_name_in_memory_gives_the_forecasts_of_any_other(frame, name):
    plain = pipeline().run(frame, *DAYS, **RUN).predictions()
    held = pipeline(name, f"{name} average").run(frame, *DAYS, **RUN).predictions()
    for model, renamed in {"A": name, "B": "B", "Avg": f"{name} average"}.items():
        [a, b] = [f[f["model"] == n].reset_index(drop=True) for f, n in ((plain, model), (held, renamed))]
        assert len(a) == 48 and b.assign(model=model).equals(a)


@pytest.mark.parametrize("name", ["../x", "a/b", "..", ""])
def test_a_forecast_kept_in_memory_takes_any_name_and_leaves_its_scratch_folder_alone(
    frame, tmp_path, monkeypatch, name
):
    """A naive model is run by its own run of the day, into a scratch folder: nothing of it may land beside that folder."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    info = InformationSet(issue_time="09:00", issue_timezone="Europe/Warsaw")
    day = "2023-02-05"

    def issue(name):
        made = ModelPipeline(information_set=info).add_model(NaiveModel(["price_d-1"], name=name))
        made.add_model(OLSModel(PREDICTORS, training_window=20, name="OLS"))
        with use_clock(FakeClock(f"{day}T08:00:00+00:00")):
            return made.forecast(frame, issue=day, deliver=name, **RUN).frame()

    assert issue(name).equals(issue("A")) and len(issue(name)) == 24
    assert not list(scratch.iterdir()) and [p.name for p in tmp_path.iterdir()] == ["scratch"]


def test_a_workflow_refuses_the_name_before_it_fetches_the_data(tmp_path, monkeypatch):
    config = {
        "data_pipeline": {"start": "2023-01-01", "end": "2023-02-05", "sources": []},
        "model_pipeline": {
            "models": [{"class": "NaiveModel", "params": {"predictors": ["price_d-1"], "name": "../x"}}],
            **{"test_start": DAYS[0], "test_end": DAYS[1], **RUN, "save_dir": "results"},
        },
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(DataPipeline, "run", lambda *a, **k: pytest.fail("fetched the data first"))
    with pytest.raises(ValueError, match="names name the results files of save_dir"):
        Workflow.load(path).run()


def test_every_other_name_still_names_its_file(frame, tmp_path):
    """Names in use today, results on disk under them included: the zone rule (letters, digits, _ and -) would refuse them."""
    for name in ("LEAR 56d", "LEAR (56 d)", "q=0.5", "OLS+wind", "naïve", "a..b", "50%", ".5", "x: y"):
        assert _names_a_file(name), name
    pipeline("LEAR (56 d)", "Avg. of 2").run(frame, *DAYS, save_dir=tmp_path, **RUN)
    assert {"lear_(56_d).jsonl", "avg._of_2.jsonl"} <= {path.name for path in tmp_path.iterdir()}
