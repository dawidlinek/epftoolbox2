"""The epftoolbox2 release and git SHA a results file's forecasts were made with, in its manifest's provenance
(`version_history`).

A resume under another release or commit mixes forecasts of both in one file (a release can change numbers), so the manifest
lists every one in the order first used, once there are two, and the resume warns, every time the file mixes them, as for
scikit-learn's release (`tests/results/test_manifest_scikit_learn.py`). It is never refused: the version is provenance. A run
that adds no forecast changes none of it, so `package_version` and `git_sha` are the last run's that added any.
`report.provenance()` shows the releases in its runtime column, for a model without a card too.
"""

import datetime
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import epftoolbox2.results.manifest as manifest_module
from epftoolbox2.exporters import CsvExporter
from epftoolbox2.models import ModelCard, OLSModel, PooledModel, ResidualModel
from epftoolbox2.pipelines import ModelPipeline

A = {"package_version": "2.3.0", "git_sha": "a" * 40}
B = {"package_version": "2.4.0", "git_sha": "b" * 40}


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")


@pytest.fixture(scope="module")
def frame():
    index = pd.date_range("2023-01-01", "2023-04-01", freq="h", tz="Europe/Warsaw", inclusive="left")
    rng = np.random.default_rng(0)
    load = 1e4 + 500 * np.cos(np.arange(len(index)) / 24 * 2 * np.pi) + rng.normal(0, 50, len(index))
    price = 50 + 0.004 * load + rng.normal(0, 3, len(index))
    out = pd.DataFrame({"price": price, "load": load}, index=index)
    out["price_d-1"] = out["price"].shift(24)
    out["load_d+1"] = out["load"].shift(-24)
    return out


CARD = ModelCard(
    family="fake-versioned",
    extra=None,
    licence="Fake-1.0",
    licence_url="https://example.invalid/fake",
    commercial_use=False,
    revenue_cap=None,
    attribution="Fake Labs",
    weights=None,
    runtime=("numpy",),
    corpus="undocumented",
    corpus_end=datetime.date(2022, 1, 1),
    released=datetime.date(2022, 1, 1),
)


class CardedOLS(OLSModel):
    _card = CARD
    _engine_ok = False


def model(kind=OLSModel):
    return kind(["price_d-1", "load_d+1"], 28, name="m")


def run(frame, save_dir, version, kind=OLSModel, monkeypatch=None):
    """A run of `kind` into `save_dir` as epftoolbox2 `version` (its release and SHA, as `_package_version` and `_git_sha`
    read them)."""
    monkeypatch.setattr(manifest_module, "_package_version", lambda: version["package_version"])
    monkeypatch.setattr(manifest_module, "_git_sha", lambda: version["git_sha"])
    return ModelPipeline().add_model(model(kind)).run(frame, "2023-03-20", "2023-03-23", horizon=1, save_dir=save_dir)


def report_of(save_dir, kind=OLSModel):
    return ModelPipeline().add_model(model(kind)).report(save_dir, "2023-03-20", "2023-03-23", horizon=1)


def versions(save_dir):
    """What a manifest says of the releases: (`package_version`, `git_sha`, `version_history`)."""
    stored = manifest(save_dir)
    return stored["package_version"], stored["git_sha"], stored.get("version_history")


def cut_short(save_dir):
    """The results file of a run that crashed halfway: the next run resumes it."""
    results = save_dir / "m.jsonl"
    lines = results.read_text().splitlines()
    results.write_text("\n".join(lines[: len(lines) // 2]) + "\n")


def manifest(save_dir):
    return json.loads((save_dir / "m.manifest.json").read_text())


def quietly(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return call()


def test_one_release_records_no_history_and_a_resume_under_another_warns_and_lists_both(frame, tmp_path, monkeypatch):
    """A run and its resume under one release write no `version_history`. A resume under another warns naming both, lists both
    in the order first used, keeps `created_at` and names its own release in `package_version`; every later run warns while
    the file mixes them, and the list doesn't grow."""
    quietly(lambda: run(frame, tmp_path, A, monkeypatch=monkeypatch))
    cut_short(tmp_path)
    quietly(lambda: run(frame, tmp_path, A, monkeypatch=monkeypatch))
    first = manifest(tmp_path)
    assert "version_history" not in first and first["package_version"] == "2.3.0"

    cut_short(tmp_path)
    with pytest.warns(
        UserWarning, match=r"made with epftoolbox2 2\.3\.0 \(aaaaaaaaaaaa\) and this run is epftoolbox2 2\.4\.0"
    ) as caught:
        report = run(frame, tmp_path, B, monkeypatch=monkeypatch)
    assert {Path(warning.filename).name for warning in caught if "version_history" in str(warning.message)} == {
        Path(__file__).name
    }
    assert versions(tmp_path) == ("2.4.0", B["git_sha"], [A, B])
    assert manifest(tmp_path)["created_at"] == first["created_at"]
    assert report.refs["m"].provenance == {"version_history": [A, B]}

    for again in (B, A):  # nothing left to forecast: the file mixes them all the same, whichever reads it
        with pytest.warns(UserWarning, match=r"mix forecasts of epftoolbox2 2\.3\.0 .* and 2\.4\.0"):
            run(frame, tmp_path, again, monkeypatch=monkeypatch)
        assert versions(tmp_path) == ("2.4.0", B["git_sha"], [A, B])
    cut_short(tmp_path)
    with pytest.warns(UserWarning, match=r"made with epftoolbox2 2\.4\.0 .* and this run is epftoolbox2 2\.3\.0"):
        run(frame, tmp_path, A, monkeypatch=monkeypatch)
    assert versions(tmp_path) == ("2.3.0", A["git_sha"], [A, B])
    assert quietly(lambda: report_of(tmp_path)).refs["m"].provenance == {"version_history": [A, B]}


def test_another_commit_counts_and_so_does_a_sha_that_couldn_t_be_read_and_without_results_nothing_mixes(
    frame, tmp_path, monkeypatch
):
    """Another commit of one release is other code: listed, with a warning. A SHA that couldn't be read (None: no repository,
    a timeout) is listed too, as nothing says it is the same code. Without results on file (the manifest stays, the results
    don't) there is nothing to mix."""
    commit = {**A, "git_sha": "c" * 40}
    unread = {**A, "git_sha": None}
    run(frame, tmp_path, A, monkeypatch=monkeypatch)
    cut_short(tmp_path)
    with pytest.warns(
        UserWarning, match=r"2\.3\.0 \(aaaaaaaaaaaa\) and this run is epftoolbox2 2\.3\.0 \(cccccccccccc\)"
    ):
        run(frame, tmp_path, commit, monkeypatch=monkeypatch)
    cut_short(tmp_path)
    with pytest.warns(UserWarning, match=r"this run is epftoolbox2 2\.3\.0 \(no git SHA\)"):
        run(frame, tmp_path, unread, monkeypatch=monkeypatch)
    assert manifest(tmp_path)["version_history"] == [A, commit, unread]

    fresh = tmp_path / "fresh"
    run(frame, fresh, A, monkeypatch=monkeypatch)
    (fresh / "m.jsonl").unlink()
    quietly(lambda: run(frame, fresh, B, monkeypatch=monkeypatch))
    assert versions(fresh) == ("2.4.0", B["git_sha"], None)


def test_a_run_that_adds_no_forecast_leaves_the_manifest_naming_the_release_that_made_them(
    frame, tmp_path, monkeypatch
):
    """Finished results read back under another release hold forecasts of the first alone: no warning, no history, and the
    manifest still names the first. The same where the run only tries skipped keys again and skips them again (it warns before
    that, as it can't know). Once it adds some, both are listed."""
    run(frame, tmp_path / "done", A, monkeypatch=monkeypatch)
    quietly(lambda: run(frame, tmp_path / "done", B, monkeypatch=monkeypatch))
    assert versions(tmp_path / "done") == ("2.3.0", A["git_sha"], None)
    assert quietly(lambda: report_of(tmp_path / "done")).provenance().empty

    gap = frame.copy()
    gap.loc["2023-03-21 05:00", "load_d+1"] = np.nan
    run(gap, tmp_path / "gap", A, monkeypatch=monkeypatch)
    with pytest.warns(UserWarning, match="the forecasts it adds needn't agree"):
        report = run(gap, tmp_path / "gap", B, monkeypatch=monkeypatch)
    assert report.forecast_counts().loc[0, "missing_test_predictors"] == 1
    assert versions(tmp_path / "gap") == ("2.3.0", A["git_sha"], None)
    assert manifest(tmp_path / "gap")["skipped"] == {"test": {"missing_test_predictors": 1}}

    cut_short(tmp_path / "gap")
    with pytest.warns(UserWarning, match="the forecasts it adds needn't agree"):
        run(gap, tmp_path / "gap", B, monkeypatch=monkeypatch)
    assert versions(tmp_path / "gap") == ("2.4.0", B["git_sha"], [A, B])


def test_a_pooled_model_s_zones_are_judged_as_a_plain_model_is(frame, tmp_path, monkeypatch):
    """A pooled run prepares each zone twice, first to see that every zone resumes: that first look lists no release."""

    def pooled(version, expected):
        monkeypatch.setattr(manifest_module, "_package_version", lambda: version["package_version"])
        monkeypatch.setattr(manifest_module, "_git_sha", lambda: version["git_sha"])
        pipeline = ModelPipeline().add_model(PooledModel(model(), name="m"))
        frames = {"PL": frame, "DE": frame * 1.1}
        pipeline.run(frames, "2023-03-20", "2023-03-23", horizon=1, save_dir=tmp_path)
        assert {zone: versions(tmp_path / zone) for zone in frames} == expected

    first = ("2.3.0", A["git_sha"], None)
    quietly(lambda: pooled(A, {"PL": first, "DE": first}))
    quietly(lambda: pooled(B, {"PL": first, "DE": first}))
    cut_short(tmp_path / "PL")
    with pytest.warns(UserWarning, match="the forecasts it adds needn't agree"):
        pooled(B, {"PL": ("2.4.0", B["git_sha"], [A, B]), "DE": first})


class DiesHalfway(OLSModel):
    """A model whose run is stopped by an error from its second issue day on, once `results` has more than `kept` lines: the
    parent takes finished days in any order, so an error raised at once could reach it before the first day's records do."""

    _engine_ok = False
    days = None
    results, kept = None, 0

    def _fit_predict(self, *args, **kwargs):
        type(self).days += 1
        if type(self).days > 24:
            deadline = time.monotonic() + 60
            while len(self.results.read_text().splitlines()) <= self.kept and time.monotonic() < deadline:
                time.sleep(0.02)
            raise RuntimeError("killed")
        return super()._fit_predict(*args, **kwargs)


def test_a_run_that_dies_leaves_its_release_on_file(frame, tmp_path, monkeypatch):
    """The history is on file before the run's first forecast: a run that is stopped halfway has added forecasts, and the next
    one, under the first release again, warns of both."""
    DiesHalfway.days = -(10**6)
    run(frame, tmp_path, A, kind=DiesHalfway, monkeypatch=monkeypatch)
    cut_short(tmp_path)
    kept = len((tmp_path / "m.jsonl").read_text().splitlines())
    DiesHalfway.days, DiesHalfway.results, DiesHalfway.kept = 0, tmp_path / "m.jsonl", kept
    with pytest.warns(UserWarning, match="the forecasts it adds"), pytest.raises(RuntimeError, match="killed"):
        run(frame, tmp_path, B, kind=DiesHalfway, monkeypatch=monkeypatch)
    assert len((tmp_path / "m.jsonl").read_text().splitlines()) > kept
    assert versions(tmp_path) == ("2.4.0", B["git_sha"], [A, B])
    DiesHalfway.days = -(10**6)
    with pytest.warns(UserWarning, match=r"made with epftoolbox2 2\.4\.0"):
        run(frame, tmp_path, A, kind=DiesHalfway, monkeypatch=monkeypatch)
    assert versions(tmp_path) == ("2.3.0", A["git_sha"], [A, B])


BOTH = "epftoolbox2 2.3.0 (aaaaaaaaaaaa) and 2.4.0 (bbbbbbbbbbbb) (the results file mixes them: version_history)"


def test_the_report_s_provenance_shows_the_releases_of_a_model_with_a_card_and_of_one_without(
    frame, tmp_path, monkeypatch
):
    """A carded model's row ends its runtime with them. A model without a card, which has no row otherwise, gets one with its
    runtime alone, in the exporters too, from the run and from the files."""
    for kind, folder in ((CardedOLS, tmp_path / "carded"), (OLSModel, tmp_path / "core")):
        assert run(frame, folder, A, kind=kind, monkeypatch=monkeypatch).provenance().empty == (kind is OLSModel)
        cut_short(folder)
        with pytest.warns(UserWarning, match="the file then mixes them"):
            report = run(frame, folder, B, kind=kind, monkeypatch=monkeypatch)
        for shown in (report, report_of(folder, kind)):
            row = shown.provenance().set_index("model").loc["m"]
            assert row["runtime"].endswith(BOTH), row["runtime"]
            if kind is OLSModel:
                assert row["runtime"] == BOTH and row.drop("runtime").isna().all()
            else:
                assert row["licence"] == "Fake-1.0" and row["test_verdict"] == "clean"
    CsvExporter(tmp_path / "out.csv").export(report)
    assert BOTH in (tmp_path / "out.provenance.csv").read_text()
    plain = ModelPipeline().add_model(model()).run(frame, "2023-03-20", "2023-03-23", horizon=1)
    assert plain.refs["m"].provenance is None  # in memory: no manifest, no history


def test_a_residual_base_s_releases_are_a_row_of_their_own(frame, tmp_path, monkeypatch):
    """A base's forecasts are in their own file, which can mix releases where the learner's doesn't."""

    def residual(version):
        monkeypatch.setattr(manifest_module, "_package_version", lambda: version["package_version"])
        monkeypatch.setattr(manifest_module, "_git_sha", lambda: version["git_sha"])
        learner = OLSModel(["load_d+1"], 14, refit="1D")
        both = ResidualModel(base=OLSModel(["price_d-1"], 28, refit="1D"), learner=learner, name="r")
        pipeline = ModelPipeline().add_model(both)
        return pipeline.run(frame, "2023-03-20", "2023-03-23", horizon=1, save_dir=tmp_path), pipeline

    residual(A)
    base = tmp_path / "r.base.jsonl"
    lines = base.read_text().splitlines()
    base.write_text("\n".join(lines[:-24]) + "\n")
    with pytest.warns(UserWarning, match=r"r\.base: the results"):
        report, pipeline = residual(B)
    for shown in (report, pipeline.report(tmp_path, "2023-03-20", "2023-03-23", horizon=1)):
        assert shown.provenance().set_index("model")["runtime"].to_dict() == {"r.base": BOTH}
