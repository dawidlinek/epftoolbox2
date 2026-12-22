"""The files a later run reads back (manifests, the zone index) are written whole or not at all, and a manifest that can't be read
is refused by name with what to do about it."""

import json
from pathlib import Path

import pytest

from epftoolbox2._files import atomic_write
from epftoolbox2.ensembles import AverageEnsemble
from epftoolbox2.models import NaiveModel
from epftoolbox2.pipelines import ModelPipeline
from epftoolbox2.pipelines.model_pipeline import read_zone_index, write_zone_index
from epftoolbox2.results import parquet_store
from epftoolbox2.results._manifest_file import read_manifest
from epftoolbox2.results.manifest import manifest_path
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


def pipeline(ensemble=False):
    made = ModelPipeline().add_model(NaiveModel(["price_d-1"], name="A")).add_model(NaiveModel(["load_d+1"], name="B"))
    return made.add_ensemble(AverageEnsemble(["A", "B"], name="Avg")) if ensemble else made


class Killed(BaseException):
    """Stands for a SIGKILL: nothing in the library handles it."""


@pytest.fixture
def killed_while_writing(monkeypatch):
    """Every `Path.write_text` from now on writes half of its text and dies there."""

    def half(self, data, *args, **kwargs):
        with open(self, "w", encoding="utf-8") as f:
            f.write(data[: len(data) // 2])
        raise Killed

    def arm():
        monkeypatch.setattr(Path, "write_text", half)

    return arm


def test_a_manifest_being_written_when_the_run_dies_stays_as_it_was(frame, tmp_path, killed_while_writing):
    pipeline().run(frame, *DAYS, save_dir=tmp_path, **RUN)
    path = manifest_path(tmp_path / "a.jsonl")
    before = path.read_bytes()
    killed_while_writing()
    with pytest.raises(Killed):
        pipeline().run(frame, *DAYS, save_dir=tmp_path, **RUN)
    assert path.read_bytes() == before


def test_a_convert_that_dies_as_it_records_the_format_leaves_the_manifest_whole(frame, tmp_path, killed_while_writing):
    pipeline().run(frame, *DAYS, save_dir=tmp_path, **RUN)
    path = manifest_path(tmp_path / "a.jsonl")
    before = path.read_bytes()
    killed_while_writing()
    with pytest.raises(Killed):
        parquet_store.convert(tmp_path, "parquet", model="A")
    assert path.read_bytes() == before


def test_a_zone_index_being_written_when_the_run_dies_stays_as_it_was(tmp_path, killed_while_writing):
    write_zone_index(tmp_path, ["PL", "CZ"])
    killed_while_writing()
    with pytest.raises(Killed):
        write_zone_index(tmp_path, ["DE"])
    assert read_zone_index(tmp_path) == ["PL", "CZ"]


@pytest.mark.parametrize("cut", ["empty", "half", "no object"])
@pytest.mark.parametrize("name", ["a", "avg"], ids=["model", "ensemble"])
def test_a_manifest_that_cant_be_read_is_refused_by_name_with_what_to_do(frame, tmp_path, cut, name):
    pipeline(ensemble=True).run(frame, *DAYS, save_dir=tmp_path, **RUN)
    path = tmp_path / f"{name}.manifest.json"
    text = path.read_text()
    path.write_text({"empty": "", "half": text[: len(text) // 2], "no object": "[]"}[cut])
    damaged = path.read_bytes()
    results = (tmp_path / f"{name}.jsonl").read_bytes()
    for call in (
        lambda: pipeline(ensemble=True).run(frame, *DAYS, save_dir=tmp_path, **RUN),
        lambda: pipeline(ensemble=True).report(tmp_path, test_start=DAYS[0], test_end=DAYS[1], horizon=1),
    ):
        with pytest.raises(ValueError, match=rf"{name}\.manifest\.json can't be read as a manifest") as refused:
            call()
        assert type(refused.value) is ValueError
        assert str(path) in str(refused.value) and "new save_dir" in str(refused.value)
    assert path.read_bytes() == damaged and (tmp_path / f"{name}.jsonl").read_bytes() == results


def test_a_live_directorys_damaged_manifest_is_not_to_be_deleted(tmp_path):
    """A live call compares its configuration with the manifest alone: without one it takes any, so the message says to keep it."""
    (tmp_path / "live.json").write_text("{}")
    path = tmp_path / "a.manifest.json"
    path.write_text('{"model')
    with pytest.raises(ValueError, match="new live directory") as refused:
        read_manifest(path)
    assert str(path) in str(refused.value) and "Don't delete it" in str(refused.value)
    assert "run again" not in str(refused.value)


@pytest.mark.parametrize("name", ["a", "avg"], ids=["model", "ensemble"])
def test_the_way_out_the_message_names_gives_the_same_forecasts(frame, tmp_path, name):
    """Delete the manifest (an ensemble's results too) and run again: accepted, and a whole manifest is written again."""
    first = pipeline(ensemble=True).run(frame, *DAYS, save_dir=tmp_path, **RUN)
    path = tmp_path / f"{name}.manifest.json"
    path.unlink()
    if name == "avg":
        (tmp_path / "avg.jsonl").unlink()
    again = pipeline(ensemble=True).run(frame, *DAYS, save_dir=tmp_path, **RUN)
    assert again.predictions().equals(first.predictions())
    assert json.loads(path.read_text())


def test_an_atomic_write_takes_any_name_the_file_system_does_and_leaves_no_temporary(tmp_path):
    longest = "ż" * 120 + ".json"  # 245 bytes of the 255 a name may have
    atomic_write(tmp_path / longest, lambda tmp: tmp.write_text("whole"))
    assert [p.name for p in tmp_path.iterdir()] == [longest] and (tmp_path / longest).read_text() == "whole"
    with pytest.raises(OSError, match="disk full"):

        def fails(tmp):
            tmp.write_text("ha")
            raise OSError("disk full")

        atomic_write(tmp_path / longest, fails)
    assert [p.name for p in tmp_path.iterdir()] == [longest] and (tmp_path / longest).read_text() == "whole"
