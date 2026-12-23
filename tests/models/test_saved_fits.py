"""A network's trained fits on disk: `ModelPipeline.run(save_dir=..., save_weights=True)` writes one file per fit
(`epftoolbox2.models.saved_fits`), and `load_fit` rebuilds its seeds and forecasts from them as the run did.

Needs the [torch] extra; skipped without it. The fits are tiny (a few epochs of 4-8 units on 28 days) and run in this
process unless a test says otherwise, as in `tests/models/test_torch_model.py`, whose frame and models these tests
reuse."""

import dataclasses
import datetime
import json
import math
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from epftoolbox2 import nets  # noqa: E402
from epftoolbox2.information_set import Availability, InformationSet  # noqa: E402
from epftoolbox2.models import MLPDailyModel, OLSModel, TorchModel, load_fit, saved_fits  # noqa: E402
from epftoolbox2.models import _engine  # noqa: E402
from epftoolbox2.models._torch import groups, trainer  # noqa: E402
from epftoolbox2.models.saved_fits import FORMAT  # noqa: E402
from epftoolbox2.pipelines import ModelPipeline  # noqa: E402
from epftoolbox2.pipelines.workflow import Workflow  # noqa: E402
from epftoolbox2.results.manifest import manifest_path  # noqa: E402
from tests.models.test_torch_core import CentredDropout, Counted, Lazy, Moments  # noqa: E402
from tests.models.test_torch_model import (  # noqa: E402
    BLOCKS,
    DAY,
    FAST,
    PERIOD,
    RULES,
    daily,
    frame,
    hourly,
    lines,
)
from tests.models.test_torch_stacks import InProcessPool  # noqa: E402

TEST = ("2023-03-20", "2023-03-21")  # a Monday and a Tuesday, no clock change
WEEK = ("2023-03-20", "2023-03-26")  # one "7D" block, Monday to Sunday (the spring switch is its Sunday)


class RandomFeatures(torch.nn.Module):
    """A fixed random projection drawn when the module is built and kept outside its `state_dict`."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.register_buffer("proj", torch.randn(n_inputs, 8), persistent=False)
        self.head = torch.nn.Linear(8, n_outputs)

    def forward(self, x):
        return self.head(torch.tanh(x @ self.proj))


class RunningMean(torch.nn.Module):
    """A running mean of its training inputs in a buffer that its `state_dict` leaves out, and a factor by integer
    key."""

    def __init__(self, n_inputs, n_outputs, factors):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.factors = factors
        self.register_buffer("mean", torch.zeros(n_inputs), persistent=False)

    def forward(self, x):
        if self.training:
            self.mean.mul_(0.9).add_(0.1 * x.detach().mean(-2))
        return self.layer(x - self.mean) * self.factors.get(0, 1.0)


class Tied(torch.nn.Module):
    """One layer used twice: one tensor under two `state_dict` names."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.a = nets.Linear(n_inputs, n_inputs)
        self.b = self.a
        self.head = nets.Linear(n_inputs, n_outputs)

    def forward(self, x):
        return self.head(self.b(self.a(x)))


class StackedBlocks(torch.nn.Module):
    """Named blocks made of `nets` layers, which a vmap stack runs: one small layer per block, then a head."""

    def __init__(self, input_sizes, n_outputs, width=4):
        super().__init__()
        self.blocks = torch.nn.ModuleDict({name: nets.Linear(size, width) for name, size in input_sizes.items()})
        self.act = nets.Activation("relu")
        self.head = nets.Linear(width * len(input_sizes), n_outputs)

    def forward(self, blocks):
        return self.head(self.act(torch.cat([self.blocks[name](t) for name, t in blocks.items()], dim=-1)))


@pytest.fixture(scope="module")
def market():
    return frame()


@pytest.fixture(autouse=True)
def in_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")
    monkeypatch.delenv(groups.TORCH_STACKS_VAR, raising=False)
    monkeypatch.setattr("epftoolbox2.models.base.ProcessPoolExecutor", InProcessPool)
    monkeypatch.setattr(_engine, "ProcessPoolExecutor", InProcessPool)
    monkeypatch.setattr(groups, "ProcessPoolExecutor", InProcessPool)
    monkeypatch.setattr(groups, "STATS", {"fallbacks": 0, "alone": 0})


class BehindDropout(torch.nn.Module):
    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.drop = CentredDropout(n_inputs)
        self.layer = nets.Linear(n_inputs, n_outputs)

    def forward(self, x):
        return self.layer(self.drop(x))


class Recalled(torch.nn.Module):
    """Keeps what training moved in a plain attribute, which no file holds."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.shift = 0.0

    def forward(self, x):
        if self.training:
            self.shift += 0.1
        return self.layer(x) + self.shift


class Moving(torch.nn.Module):
    """Moves something of its own whenever it forecasts: a parameter without a gradient, a buffer that its first forecast
    makes, a plain attribute, or a generator."""

    def __init__(self, n_inputs, n_outputs, what):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.what = what
        self.average = torch.nn.Parameter(torch.zeros(n_inputs), requires_grad=False)
        self.register_buffer("reference", None, persistent=False)
        self.calls = 0
        self.rng = np.random.default_rng(7)

    def forward(self, x):
        if self.training:
            return self.layer(x)
        if self.what == "parameter":
            with torch.no_grad():
                self.average.mul_(0.9).add_(0.1 * x.mean(-2))
            return self.layer(x - self.average)
        if self.what == "buffer":
            if self.reference is None:
                self.reference = x.mean(-2)
            return self.layer(x - self.reference)
        if self.what == "attribute":
            self.calls += 1
            return self.layer(x) + 0.05 * self.calls
        return self.layer(x) + 0.1 * float(self.rng.normal())


class Keeps(torch.nn.Module):
    """Keeps its last output, with its graph or as a stack's own kind of tensor, and has one layer under two names:
    `copy.deepcopy` refuses it once it has been called."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.again = self.layer
        self.last = None

    def forward(self, x):
        self.last = self.again(x)
        return self.last


class Shared(torch.nn.Module):
    """Buffers without memory of their own: one value expanded over the inputs, and two views of one tensor, each assigned
    in training."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.register_buffer("scale", torch.full((1,), 0.5).expand(n_inputs), persistent=False)
        z = torch.zeros(n_inputs, 1)
        self.register_buffer("mean", z)
        self.register_buffer("size", z.view(-1))

    def forward(self, x):
        if self.training:
            now = x.detach()
            self.mean = 0.9 * self.mean + 0.1 * now.mean(-2)[:, None]
            self.size = 0.9 * self.size + 0.1 * now.abs().mean(-2)
        return self.layer((x - self.mean[:, 0]) * self.scale / (1.0 + self.size))


class Started(torch.nn.Module):
    """A buffer over a weight's own memory, which training moves with it."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.register_buffer("weight", self.layer.weight.detach())

    def forward(self, x):
        return self.layer(x) + self.weight.sum()


class Hooked(torch.nn.Module):
    """A hook, a function over the module, moves a buffer at every call and keeps what `forward` reads."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.register_buffer("mean", torch.zeros(n_inputs))
        self.features = None

        def track(module, args, out):
            self.mean.mul_(0.9).add_(0.1 * args[0].detach().mean(-2))
            self.features = args[0]

        self.layer.register_forward_hook(track)

    def forward(self, x):
        out = self.layer(x)
        return out + 0.1 * self.features.sum(-1, keepdim=True) + self.mean.sum()


class Sparse(torch.nn.Module):
    """Mixes its inputs by a sparse constant."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.register_buffer("mix", (0.5 * torch.eye(n_inputs)).to_sparse())

    def forward(self, x):
        return self.layer(torch.sparse.mm(self.mix, x.T).T)


class NoNumber(torch.nn.Module):
    """Forecasts no number for one hour."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)

    def forward(self, x):
        out = self.layer(x)
        return out if self.training else torch.where(torch.arange(out.shape[-1]) == 5, torch.nan, out)


class Centred(torch.nn.Module):
    """Its output for a row depends on the call's other rows."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)

    def forward(self, x):
        return self.layer(x - x.mean(-2, keepdim=True))


class Listed(torch.nn.Module):
    """Reads its weights from a plain list, as hand-written cells do."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.weight = torch.nn.Parameter(0.1 * torch.randn(n_inputs, n_outputs))
        self.bias = torch.nn.Parameter(torch.zeros(n_outputs))
        self.held = [self.weight, self.bias]

    def forward(self, x):
        weight, bias = self.held
        return x @ weight + bias


class OwnFit(MLPDailyModel):
    def _fit_rows(self, x, y, y_mask):
        return super()._fit_rows(x, y, y_mask)


def run_saved(model, market, save_dir, test=TEST, horizon=2, save_weights=True):
    ModelPipeline().add_model(model).run(
        market, test=test, horizon=horizon, save_dir=str(save_dir), save_weights=save_weights
    )
    return forecasts(save_dir, model)


def forecasts(save_dir, model):
    """{(run date, period, horizon): prediction} of the model's stored forecasts."""
    path = ModelPipeline.results_path(save_dir, model, "jsonl")
    records = [json.loads(line) for line in lines(path)]
    return {(r["run_date"], r["hour"], r["horizon"]): r["prediction"] for r in records if r["status"] == "ok"}


def issue_row(market, day, predictors=None, period=None):
    """The row a forecast issued on `day` reads its inputs from: the day's last (of its period's, with `period`), every
    column without `predictors`."""
    rows = market[np.array([stamp.date() == day for stamp in market.index])]
    if period is not None:
        rows = rows[rows.index.hour == period]
    return (rows if predictors is None else rows[predictors]).iloc[[-1]]


def days_of(first, last):
    return [day.date() for day in pd.date_range(first, last)]


def same_payload(left, right):
    """Two files' contents, value for value and tensor for tensor (a NaN equals a NaN)."""
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_payload(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(map(same_payload, left, right))
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.allclose(left, right, rtol=0, atol=0, equal_nan=True)
    return left == right


def stored_manifest(save_dir, model):
    manifest = json.loads(manifest_path(ModelPipeline.results_path(save_dir, model, "jsonl")).read_text())
    return {key: value for key, value in manifest.items() if key not in ("created_at", "updated_at")}


def pipeline_of(models):
    pipeline = ModelPipeline()
    for model in models:
        pipeline.add_model(model)
    return pipeline


def test_a_day_model_writes_one_file_per_fit_and_a_loaded_fit_forecasts_as_the_run_to_the_bit(market, tmp_path):
    """`refit="1D"`, two issue days and two horizons: four fits, four files by anchor and horizon. Each loaded fit has
    its seeds, its training rows (ending where the information set says: the newest target known on the anchor is D-1's)
    and forecasts every period of its issue day from that day's row exactly as the run stored them."""
    model = daily(refit="1D")
    stored = run_saved(model, market, tmp_path)
    listing = saved_fits(tmp_path, model.name)
    anchors = [datetime.date(2023, 3, 20), datetime.date(2023, 3, 21)]
    assert list(zip(listing["anchor"], listing["horizon"])) == [(a, h) for a in anchors for h in (1, 2)]
    assert listing["period"].isna().all() and listing["window"].isna().all()
    assert sorted(Path(p).name for p in listing["path"]) == [
        "2023-03-20_h1.pt",
        "2023-03-20_h2.pt",
        "2023-03-21_h1.pt",
        "2023-03-21_h2.pt",
    ]
    compared = set()
    for path in listing["path"]:
        assert torch.load(path, weights_only=True)["format"] == FORMAT  # plain values and tensors only
        fit = load_fit(path)
        assert (fit.model, fit.output, fit.period, fit.refit) == (model.name, "day", None, "1D")
        assert fit.seeds == 2 and all(isinstance(net, torch.nn.Module) and not net.training for net in fit.members)
        assert fit.train_dates.max().date() == fit.anchor - datetime.timedelta(days=fit.horizon + 1)
        assert len(fit.train_dates) == len(fit.train_x) == len(fit.train_y) <= 28
        assert fit.train_x.shape[1] == len(fit.predictors) and fit.train_y.shape[1] == 24
        row = issue_row(market, fit.anchor, fit.predictors)
        assert fit.predict_members(row).shape == (2, 1, 24) and fit.scale(row).shape == (1, len(fit.predictors))
        predicted = fit.predict(row)[0]
        for period in range(24):
            key = (fit.anchor.isoformat(), period, fit.horizon)
            assert stored[key] == predicted[period], key
            compared.add(key)
    assert compared == set(stored)


@pytest.mark.parametrize("refit", ["7D", None])
def test_a_period_model_writes_one_file_per_period_and_forecasts_each_row_as_the_run(market, tmp_path, refit):
    """`MLPHourlyModel`: with `"7D"` one fit per period on the Monday serves both days; with `refit=None` each forecast
    is a fit of its own, its issue day the anchor. Each loaded fit forecasts its period's issue rows as stored, to the
    bit (its scaler's target standardisation mapped back too)."""
    model = hourly(refit=refit)
    test = TEST if refit else ("2023-03-21", "2023-03-21")
    stored = run_saved(model, market, tmp_path, test=test, horizon=1)
    listing = saved_fits(tmp_path, model.name)
    anchors = {datetime.date(2023, 3, 20) if refit else datetime.date(2023, 3, 21)}
    assert set(listing["anchor"]) == anchors and sorted(listing["period"]) == list(range(24))
    compared = set()
    for path in listing["path"]:
        fit = load_fit(path)
        assert fit.output == "period" and fit.train_y.ndim == 1
        days = [datetime.date.fromisoformat(day) for day in test]
        for day in sorted(set(days)):
            predicted = fit.predict(issue_row(market, day, fit.predictors, fit.period))
            key = (day.isoformat(), fit.period, 1)
            assert predicted.shape == (1,) and stored[key] == predicted[0], key
            compared.add(key)
    assert compared == set(stored)


def test_named_blocks_in_a_vmap_stack_load_into_modules_of_their_own(market, tmp_path):
    """A stack's seeds come out of the stacked tensors under the module's own names: each loads into a module of its
    block sizes and, run alone, forecasts what the stack did up to float32 rounding."""
    model = TorchModel(
        module=StackedBlocks, inputs=BLOCKS, name="blocks", refit="1D", stack="vmap", pad_to=4, **{**FAST, "seeds": 3}
    )
    stored = run_saved(model, market, tmp_path, horizon=1)
    listing = saved_fits(tmp_path, "blocks")
    assert len(listing) == 2
    for path in listing["path"]:
        fit = load_fit(path)
        assert list(fit.inputs) == list(BLOCKS) and fit.seeds == 3 and fit.runtime["stack"] == "vmap"
        predicted = fit.predict(issue_row(market, fit.anchor, fit.predictors))[0]
        expected = [stored[(fit.anchor.isoformat(), period, 1)] for period in range(24)]
        np.testing.assert_allclose(predicted, expected, rtol=1e-5, atol=1e-4)


def test_saving_weights_changes_no_record_or_manifest(market, tmp_path):
    model = daily(refit="1D")
    run_saved(model, market, tmp_path / "with")
    run_saved(model, market, tmp_path / "without", save_weights=False)
    paths = {name: ModelPipeline.results_path(tmp_path / name, model, "jsonl") for name in ("with", "without")}
    assert lines(paths["with"]) == lines(paths["without"])
    manifests = {name: json.loads(manifest_path(path).read_text()) for name, path in paths.items()}
    for manifest in manifests.values():
        manifest.pop("created_at"), manifest.pop("updated_at")  # when each was written
    assert manifests["with"] == manifests["without"]
    assert not (tmp_path / "without" / "adapter.weights").exists()


def test_save_weights_refuses_a_run_without_save_dir_or_a_network_and_other_models_write_nothing(market, tmp_path):
    ols = OLSModel(PERIOD, training_window=28, name="ols")
    with pytest.raises(ValueError, match="none of the models"):
        ModelPipeline().add_model(ols).run(market, test=TEST, horizon=1, save_dir=str(tmp_path), save_weights=True)
    with pytest.raises(ValueError, match="give save_dir"):
        ModelPipeline().add_model(daily()).run(market, test=TEST, horizon=1, save_weights=True)
    with pytest.raises(ValueError, match="OLSModel has none"):
        ols.run(market, *TEST, horizon=1, save_to=str(tmp_path / "alone" / "ols.jsonl"), save_weights=True)
    both = tmp_path / "both"
    ModelPipeline().add_model(ols).add_model(daily(refit="1D")).run(
        market, test=TEST, horizon=1, save_dir=str(both), save_weights=True
    )
    assert sorted(path.name for path in both.glob("*.weights")) == ["adapter.weights"]
    assert len(saved_fits(both, "adapter")) == 2 and saved_fits(both, "ols").empty


def test_a_class_without_an_import_path_loads_with_the_class_given(market, tmp_path):
    class Local(torch.nn.Module):
        def __init__(self, n_inputs, n_outputs):
            super().__init__()
            self.layer = torch.nn.Linear(n_inputs, n_outputs)

        def forward(self, x):
            return self.layer(x)

    model = TorchModel(module=Local, predictors=DAY, name="local", refit="1D", **FAST)
    stored = run_saved(model, market, tmp_path, test=("2023-03-20", "2023-03-20"), horizon=1)
    (path,) = saved_fits(tmp_path, "local")["path"]
    with pytest.raises(ValueError, match="pass the class itself"):
        load_fit(path)
    fit = load_fit(path, module=Local)
    predicted = fit.predict(issue_row(market, fit.anchor, fit.predictors))[0]
    assert [stored[("2023-03-20", period, 1)] for period in range(24)] == list(predicted)


def test_a_resumed_run_writes_the_fits_it_makes_and_leaves_the_others(market, tmp_path):
    """A run cut short after its first day (the second day's records and file gone) resumes: it fits the second day
    alone, writes its file again, the same bytes, and leaves the first day's file as it was."""
    model = daily(refit="1D")
    run_saved(model, market, tmp_path, horizon=1)
    results = ModelPipeline.results_path(tmp_path, model, "jsonl")
    first, second = (tmp_path / "adapter.weights" / f"2023-03-{day}_h1.pt" for day in (20, 21))
    kept = [line for line in lines(results) if json.loads(line)["run_date"] != "2023-03-21"]
    results.write_text("".join(f"{line}\n" for line in kept))  # interrupted after the first day
    before = second.read_bytes()
    second.unlink()
    untouched = (first.read_bytes(), first.stat().st_mtime_ns)
    run_saved(model, market, tmp_path, horizon=1)
    assert (first.read_bytes(), first.stat().st_mtime_ns) == untouched  # a stored forecast's fit isn't made again
    assert second.read_bytes() == before


def test_a_fit_whose_seed_diverged_writes_no_file(market, monkeypatch, tmp_path):
    real = trainer.train_members
    calls = []

    def first_fails(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append(1)
        if len(calls) == 1:
            failed = result.failed.copy()
            failed[1] = True
            return dataclasses.replace(result, failed=failed)
        return result

    monkeypatch.setattr(trainer, "train_members", first_fails)
    run_saved(daily(), market, tmp_path, test=("2023-03-25", "2023-03-28"), horizon=1)
    assert list(saved_fits(tmp_path, "adapter")["anchor"]) == [datetime.date(2023, 3, 27)]


def test_a_list_of_windows_writes_each_window_s_fit_and_their_mean_is_the_forecast(market, tmp_path):
    model = daily(refit="1D", training_window=[14, 28])
    stored = run_saved(model, market, tmp_path, test=("2023-03-21", "2023-03-21"), horizon=1)
    listing = saved_fits(tmp_path, "adapter")
    assert list(listing["window"]) == [0, 1]
    fits = [load_fit(path) for path in listing["path"]]
    assert [fit.window for fit in fits] == [14, 28] and len(fits[0].train_dates) < len(fits[1].train_dates)
    day = datetime.date(2023, 3, 21)
    each = [fit.predict(issue_row(market, day, fit.predictors))[0] for fit in fits]
    for period in range(24):
        assert stored[(day.isoformat(), period, 1)] == math.fsum([each[0][period], each[1][period]]) / 2


def test_fits_from_worker_processes_load_and_forecast_as_stored(market, tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "2")
    monkeypatch.setattr("epftoolbox2.models.base.ProcessPoolExecutor", ProcessPoolExecutor)
    model = daily(refit="1D")
    stored = run_saved(model, market, tmp_path, horizon=1)
    for path in saved_fits(tmp_path, "adapter")["path"]:
        fit = load_fit(path)
        predicted = fit.predict(issue_row(market, fit.anchor, fit.predictors))[0]
        assert [stored[(fit.anchor.isoformat(), period, 1)] for period in range(24)] == list(predicted)


def test_a_stack_in_worker_processes_writes_the_files_of_the_run_in_this_one(market, tmp_path, monkeypatch):
    def run(save_dir):
        models = [daily(name=f"m{i}", refit="7D", stack="vmap", pad_to=4, random_state=i) for i in range(2)]
        pipeline_of(models).run(market, test=TEST, horizon=2, save_dir=str(save_dir), save_weights=True)

    run(tmp_path / "here")
    monkeypatch.setenv("MAX_PROCESSES", "2")
    monkeypatch.setattr(groups, "ProcessPoolExecutor", ProcessPoolExecutor)
    run(tmp_path / "pool")
    for name in ("m0", "m1"):
        here, pool = (saved_fits(tmp_path / where, name)["path"] for where in ("here", "pool"))
        assert len(here) == len(pool) == 2
        for left, right in zip(here, pool):
            assert same_payload(*(torch.load(path, weights_only=True) for path in (left, right)))


def test_the_workflow_key_round_trips(tmp_path):
    workflow = Workflow(
        data_start="2023-01-01", data_end="2023-02-01", model_save_dir="results", model_save_weights=True
    )
    assert workflow.to_dict()["model_pipeline"]["save_weights"] is True
    workflow.save(tmp_path / "w.yaml")
    assert Workflow.load(tmp_path / "w.yaml").model_save_weights is True
    plain = Workflow(data_start="2023-01-01", data_end="2023-02-01")
    assert "save_weights" not in plain.to_dict()["model_pipeline"] and plain.model_save_weights is False


def test_saved_fits_of_a_directory_without_fits_is_empty(tmp_path):
    listing = saved_fits(tmp_path / "missing")
    assert listing.empty and list(listing.columns) == ["path", "anchor", "horizon", "period", "window", "list_hash"]


def test_a_run_over_zones_writes_each_zone_s_fits_in_its_folder(market, tmp_path):
    ModelPipeline().add_model(daily(refit="1D")).run(
        {"PL": market, "CZ": market}, test=TEST, horizon=1, save_dir=str(tmp_path), save_weights=True
    )
    for zone in ("PL", "CZ"):
        listing = saved_fits(tmp_path / zone, "adapter")
        assert list(listing["anchor"]) == [datetime.date(2023, 3, 20), datetime.date(2023, 3, 21)]


def test_what_a_module_draws_outside_its_state_dict_is_rebuilt_as_the_run_built_it(market, tmp_path):
    """A seed is rebuilt from its own keys, as the trainer built it: a buffer that isn't saved (a random projection) is
    the run's, and the loaded fit forecasts the stored forecasts to the bit."""
    model = TorchModel(module=RandomFeatures, predictors=DAY, name="rf", refit="1D", **FAST)
    stored = run_saved(model, market, tmp_path, test=("2023-03-20", "2023-03-20"), horizon=1)
    (path,) = saved_fits(tmp_path, "rf")["path"]
    fit = load_fit(path)
    predicted = fit.predict(issue_row(market, fit.anchor, fit.predictors))[0]
    assert [stored[("2023-03-20", period, 1)] for period in range(24)] == list(predicted)


@pytest.mark.parametrize("stack", ["loop", "vmap"])
def test_a_buffer_moved_by_training_and_an_integer_key_are_the_run_s(market, tmp_path, stack):
    """Both would load silently as another network: the buffer as it was built, the factor under the key "0"."""
    model = TorchModel(
        module=RunningMean,
        module_params={"factors": {0: 3.0}},
        predictors=DAY,
        name="rm",
        refit="1D",
        stack=stack,
        **FAST,
    )
    stored = run_saved(model, market, tmp_path, test=("2023-03-20", "2023-03-20"), horizon=1)
    (path,) = saved_fits(tmp_path, "rm")["path"]
    fit = load_fit(path)
    assert fit.module_params == {"factors": {0: 3.0}} and all(net.mean.abs().max() > 0 for net in fit.members)
    predicted = fit.predict(issue_row(market, fit.anchor))[0]
    expected = [stored[("2023-03-20", period, 1)] for period in range(24)]
    if stack == "loop":
        assert expected == list(predicted)
    else:
        np.testing.assert_allclose(predicted, expected, rtol=1e-5, atol=1e-4)


class Spectrum(torch.nn.Module):
    """A running mean of the inputs' spectrum: `forward` makes a float buffer complex."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.register_buffer("spectrum", torch.zeros(n_inputs // 2 + 1))

    def forward(self, x):
        if self.training:
            self.spectrum = 0.9 * self.spectrum + 0.1 * torch.fft.rfft(x.detach()).mean(-2)
        return self.layer(x - torch.fft.irfft(self.spectrum, n=x.shape[-1]))


class DoubleMean(torch.nn.Module):
    """A running mean kept in double precision in a buffer built in single."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nets.Linear(n_inputs, n_outputs)
        self.register_buffer("mean", torch.zeros(n_inputs))

    def forward(self, x):
        if self.training:
            self.mean = 0.9 * self.mean.double() + 0.1 * x.detach().double().mean(-2)
        return self.layer((x - self.mean).float())


@pytest.mark.parametrize("early_stopping", [0.2, 0.0])
@pytest.mark.parametrize(
    "module, params, stack",
    [
        (Moments, {}, "loop"),
        (Counted, {}, "loop"),
        (Counted, {}, "vmap"),
        (BehindDropout, {}, "loop"),
        (BehindDropout, {}, "vmap"),
        (Lazy, {}, "loop"),
        (Lazy, {"persistent": True}, "loop"),
        (Spectrum, {}, "loop"),
        (DoubleMean, {}, "loop"),
    ],
)
def test_whatever_buffers_training_moved_a_loaded_fit_forecasts_the_stored(
    market, tmp_path, module, params, stack, early_stopping
):
    """Two buffers registered with one tensor were loaded as one again, an integer buffer assigned a float was cut to an
    integer, and the buffer of a `nets.Dropout` subclass was left out: up to 11 EUR/MWh off without a word."""
    settings = dict(FAST, early_stopping=early_stopping)
    model = TorchModel(
        module=module, module_params=params, predictors=DAY, name="odd", refit="1D", stack=stack, **settings
    )
    stored = run_saved(model, market, tmp_path, test=("2023-03-20", "2023-03-20"), horizon=1)
    (path,) = saved_fits(tmp_path, "odd")["path"]
    fit = load_fit(path)
    predicted = fit.predict(issue_row(market, fit.anchor))[0]
    expected = [stored[("2023-03-20", period, 1)] for period in range(24)]
    if stack == "loop":
        assert expected == list(predicted)
    else:
        np.testing.assert_allclose(predicted, expected, rtol=1e-5, atol=1e-4)


def test_a_network_that_a_file_doesn_t_give_back_is_refused(market, tmp_path, monkeypatch):
    """What training moved outside the buffers is lost, and a module whose code changed is another: either would forecast
    something else, so the rebuilt network must give the trained one's outputs."""
    day = ("2023-03-20", "2023-03-20")
    recalled = TorchModel(module=Recalled, predictors=DAY, name="recalled", refit="1D", **FAST)
    run_saved(recalled, market, tmp_path, test=day, horizon=1)
    (path,) = saved_fits(tmp_path, "recalled")["path"]
    with pytest.raises(ValueError, match="doesn't give the trained one's outputs"):
        load_fit(path)
    assert load_fit(path, check=False).seeds == FAST["seeds"]

    model = TorchModel(module=RandomFeatures, predictors=DAY, name="changed", refit="1D", **FAST)
    run_saved(model, market, tmp_path, test=day, horizon=1)
    (path,) = saved_fits(tmp_path, "changed")["path"]
    load_fit(path)
    monkeypatch.setattr(RandomFeatures, "forward", lambda self, x: self.head(torch.sin(x @ self.proj)))
    with pytest.raises(ValueError, match="doesn't give the trained one's outputs"):
        load_fit(path)


@pytest.mark.parametrize("what", ["parameter", "buffer", "attribute", "generator"])
@pytest.mark.parametrize("stack", ["loop", "vmap"])
def test_a_module_that_moves_as_it_forecasts_forecasts_the_same_with_its_weights_saved(market, tmp_path, stack, what):
    """The outputs a file keeps for the check at load are the run's own first ones: one more call of the trained network
    would move what the next one starts from (up to 60 EUR/MWh off)."""
    model = TorchModel(
        module=Moving,
        module_params={"what": what},
        predictors=DAY,
        name="moving",
        refit="7D",
        stack=stack,
        **dict(FAST, early_stopping=0.0),
    )
    days = dict(test=("2023-03-20", "2023-03-22"), horizon=1)
    without = run_saved(model, market, tmp_path / "without", save_weights=False, **days)
    assert run_saved(model, market, tmp_path / "with", **days) == without
    assert len(saved_fits(tmp_path / "with", "moving")) == 1


@pytest.mark.parametrize("early_stopping", [0.2, 0.0])
@pytest.mark.parametrize("stack", ["loop", "vmap"])
@pytest.mark.parametrize("module", [Keeps, Shared, Started, Hooked])
def test_a_module_that_is_hard_to_rebuild_is_checked_and_loads(market, tmp_path, module, stack, early_stopping):
    """Each was saved without the check, or refused at load though its file was sound."""
    settings = dict(FAST, early_stopping=early_stopping)
    model = TorchModel(module=module, predictors=DAY, name="hard", refit="1D", stack=stack, **settings)
    days = dict(test=("2023-03-20", "2023-03-20"), horizon=1)
    stored = run_saved(model, market, tmp_path / "with", **days)
    assert stored == run_saved(model, market, tmp_path / "without", save_weights=False, **days)
    (path,) = saved_fits(tmp_path / "with", "hard")["path"]
    predicted = load_fit(path).predict(issue_row(market, datetime.date(2023, 3, 20)))[0]
    expected = [stored[("2023-03-20", period, 1)] for period in range(24)]
    if stack == "loop":
        assert expected == list(predicted)
    else:
        np.testing.assert_allclose(predicted, expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "module, settings",
    [(Centred, dict(refit="14D", training_window=10)), (Listed, dict(refit="7D")), (Sparse, dict(refit="7D"))],
    ids=["fewer rows than a call", "weights in a list", "a sparse buffer"],
)
def test_the_check_at_load_passes_a_sound_file(market, tmp_path, module, settings):
    model = TorchModel(module=module, predictors=DAY, name="sound", stack="loop", **{**FAST, **settings})
    stored = run_saved(model, market, tmp_path, test=("2023-03-20", "2023-03-20"), horizon=1)
    (path,) = saved_fits(tmp_path, "sound")["path"]
    fit = load_fit(path)
    if module is not Centred:  # forecast by itself, up to rounding; the other reads its whole block
        predicted = fit.predict(issue_row(market, datetime.date(2023, 3, 20)))[0]
        np.testing.assert_allclose(predicted, [stored[("2023-03-20", p, 1)] for p in range(24)], rtol=1e-5, atol=1e-4)
    assert len(fit.train_dates) == (10 if module is Centred else FAST["training_window"])


def test_a_fit_whose_first_forecast_has_no_number_loads(market, tmp_path):
    settings = dict(FAST, early_stopping=0.0)
    model = TorchModel(module=NoNumber, predictors=DAY, name="gap", refit="1D", stack="loop", **settings)
    stored = run_saved(model, market, tmp_path, test=("2023-03-20", "2023-03-20"), horizon=1)
    assert len(stored) == 23  # the hour without a number is a skip
    (path,) = saved_fits(tmp_path, "gap")["path"]
    predicted = load_fit(path).predict(issue_row(market, datetime.date(2023, 3, 20)))[0]
    assert np.isnan(predicted[5])
    assert all(stored[("2023-03-20", period, 1)] == predicted[period] for period in range(24) if period != 5)


def test_a_block_s_fit_isn_t_replaced_by_another_one_of_the_same_block(market, tmp_path):
    """A run extended within a refit block fits the block again and writes its file again. After its rows or settings
    changed that is another fit, and the file would no longer be of the forecasts stored first."""
    later = dict(test=WEEK, horizon=1, save_dir=str(tmp_path), save_weights=True, allow_manifest_mismatch=True)
    model = daily(refit="7D")
    first = run_saved(model, market, tmp_path, horizon=1)
    (path,) = saved_fits(tmp_path, "adapter")["path"]
    before = torch.load(path, weights_only=True)
    revised = market.copy()
    revised.loc["2023-03-01":"2023-03-09"] *= 1.05
    for frame_, other in ((revised, model), (market, daily(refit="7D", lr=2 * FAST["lr"]))):
        with pytest.raises(RuntimeError, match="holds the fit that made forecasts stored already"):
            pipeline_of([other]).run(frame_, **later)
        assert same_payload(before, torch.load(path, weights_only=True))
        assert forecasts(tmp_path, model) == first
    pipeline_of([model]).run(market, **later)  # the same rows and settings: the same fit
    assert same_payload(before, torch.load(path, weights_only=True))
    assert len(forecasts(tmp_path, model)) > len(first)


def test_a_period_fit_refuses_rows_of_another_period(market, tmp_path):
    day = ("2023-03-20", "2023-03-20")
    run_saved(hourly(refit="1D"), market, tmp_path, test=day, horizon=1)
    (folder,) = tmp_path.glob("*.weights")
    fit = load_fit(saved_fits(folder)["path"][5])
    assert fit.period == 5
    own = issue_row(market, fit.anchor, period=5)
    assert np.isfinite(fit.predict(own)).all()
    assert np.array_equal(fit.predict(own), fit.predict(own.tz_convert("UTC")))  # by the instant, whatever its zone
    for rows in (issue_row(market, fit.anchor, period=6), market.loc["2023-03-20"]):
        with pytest.raises(ValueError, match="this fit forecasts period 5"):
            fit.predict(rows)


def test_blocks_that_share_a_column_and_a_day_whose_last_rows_lack_one(market, tmp_path):
    """The run reads each column's last finite value of the issue day: so does the day's last row, filled from the
    earlier."""
    day = datetime.date(2023, 3, 20)
    holed = market.copy()
    late = np.array([stamp.date() == day and stamp.hour >= 22 for stamp in holed.index])
    holed.loc[late, "load_h08_d+1"] = np.nan
    model = TorchModel(module=StackedBlocks, inputs={"a": DAY[:6], "b": DAY[4:]}, name="shared", refit="1D", **FAST)
    stored = run_saved(model, holed, tmp_path, test=(day.isoformat(), day.isoformat()), horizon=1)
    (path,) = saved_fits(tmp_path, "shared")["path"]
    fit = load_fit(path)
    assert len(set(fit.predictors)) < len(fit.predictors)
    assert np.isnan(fit.predict(issue_row(holed, day))).all()
    row = holed.loc[day.isoformat()].ffill().iloc[[-1]]
    for x in (row, row[fit.predictors], row.iloc[0], row[fit.predictors].iloc[0], row[fit.predictors].to_numpy()):
        assert [stored[(day.isoformat(), period, 1)] for period in range(24)] == list(fit.predict(x)[0])


def test_a_layer_used_twice_in_a_vmap_stack_saves_under_both_names(market, tmp_path):
    model = TorchModel(module=Tied, predictors=DAY, name="tied", refit="1D", stack="vmap", pad_to=2, **FAST)
    stored = run_saved(model, market, tmp_path, test=("2023-03-20", "2023-03-20"), horizon=1)
    plain = run_saved(
        model, market, tmp_path / "plain", test=("2023-03-20", "2023-03-20"), horizon=1, save_weights=False
    )
    assert stored == plain and len(stored) == 24
    (path,) = saved_fits(tmp_path, "tied")["path"]
    fit = load_fit(path)
    predicted = fit.predict(issue_row(market, fit.anchor, fit.predictors))[0]
    np.testing.assert_allclose(
        predicted, [stored[("2023-03-20", period, 1)] for period in range(24)], rtol=1e-5, atol=1e-4
    )


def test_a_day_fit_s_stored_targets_are_what_it_trained_on_under_newest_target_published(market, tmp_path):
    """Under `newest_target="published"` a target not out by the issue time is masked in the fit; the file stores it as
    NaN, never as the value the run didn't know."""
    info = InformationSet("11:45", "Europe/Brussels", rules={**RULES, "price": Availability.realised("1h")})
    model = daily(refit="1D", newest_target="published")
    ModelPipeline(information_set=info).add_model(model).run(
        market, test=("2023-03-13", "2023-03-13"), horizon=1, save_dir=str(tmp_path), save_weights=True
    )
    (path,) = saved_fits(tmp_path, model.name)["path"]
    fit = load_fit(path)
    assert fit.newest_target == "published"
    assert (~fit.target_mask).any()  # the issue day's eve: its afternoon isn't published by 11:45
    assert np.isnan(fit.train_y[~fit.target_mask]).all() and np.isfinite(fit.train_y[fit.target_mask]).all()


@pytest.mark.parametrize(
    "params", [{"refit": "7D"}, {"refit": "3D", "refit_from": "2023-03-20"}], ids=["7D", "3D_from"]
)
def test_a_block_s_rows_in_one_call_give_its_forecasts_to_the_bit(market, tmp_path, params):
    """A refit block is predicted in one call of its nominal length: the block's issue rows together give what was
    stored, a block cut short by the test window too (the run pads it, and so does `predict`)."""
    model = daily(**params)
    stored = run_saved(model, market, tmp_path, test=WEEK, horizon=1)
    listing = saved_fits(tmp_path, "adapter")
    length = int(params["refit"][:-1])
    assert list(listing["anchor"]) == days_of(*WEEK)[::length]
    compared = set()
    for path in listing["path"]:
        fit = load_fit(path)
        assert (fit.refit, fit.refit_from) == (params["refit"], params.get("refit_from"))
        block = [day for day in days_of(*WEEK) if 0 <= (day - fit.anchor).days < length]
        predicted = fit.predict(pd.concat([issue_row(market, day) for day in block]))
        for row, day in enumerate(block):
            for period in range(24):
                key = (day.isoformat(), period, 1)
                if key in stored:  # not 02:00 of the spring switch
                    assert stored[key] == predicted[row, period], key
                    compared.add(key)
    assert compared == set(stored)


def test_a_model_fitted_once_writes_one_file_from_its_refit_day(market, tmp_path):
    model = daily(refit="once", refit_from="2023-03-20")
    stored = run_saved(model, market, tmp_path, test=("2023-03-20", "2023-03-24"), horizon=1)
    (path,) = saved_fits(tmp_path, "adapter")["path"]
    fit = load_fit(path)
    assert (fit.refit, fit.refit_from, fit.anchor) == ("once", "2023-03-20", datetime.date(2023, 3, 20))
    days = days_of("2023-03-20", "2023-03-24")
    predicted = fit.predict(pd.concat([issue_row(market, day) for day in days]))
    for row, day in enumerate(days):
        assert [stored[(day.isoformat(), period, 1)] for period in range(24)] == list(predicted[row])


def test_a_row_without_its_inputs_is_nan_and_the_others_keep_their_forecasts(market, tmp_path):
    model = daily(refit="7D")
    run_saved(model, market, tmp_path, horizon=1)
    (path,) = saved_fits(tmp_path, "adapter")["path"]
    fit = load_fit(path)
    rows = pd.concat([issue_row(market, day, fit.predictors) for day in days_of(*TEST)])
    whole = fit.predict(rows)
    holed = pd.concat([rows.iloc[:1], rows.iloc[:1] * np.nan, rows.iloc[1:]])
    predicted = fit.predict(holed)
    assert np.isnan(predicted[1]).all()
    np.testing.assert_array_equal(predicted[[0, 2]], whole)
    assert np.isnan(fit.predict(rows * np.nan)).all()
    with pytest.raises(KeyError, match="the frame lacks"):
        fit.predict(rows.iloc[:, 1:])


@pytest.mark.parametrize(
    "target",
    [
        {"normalise_by": "load_d+{horizon}", "bounds": (0.0, 0.08)},
        {"zero_when": "is_weekend_d+{horizon}", "bounds": (None, 60.0)},
    ],
    ids=["normalise_by", "zero_when"],
)
def test_a_per_row_target_is_undone_from_the_issue_row(market, tmp_path, target):
    """A period model's per-row target: the file names its columns at the fit's horizon, `predict` reads them from the
    issue row, and the forecasts are those stored (a weekend's 0 with `zero_when`, cut at `bounds`)."""
    model = hourly(refit="7D", **target)
    test = ("2023-03-23", "2023-03-25")  # Thursday to Saturday, forecasts of Friday to Sunday
    stored = run_saved(model, market, tmp_path, test=test, horizon=1)
    compared = set()
    for path in saved_fits(tmp_path, "adapter")["path"]:
        fit = load_fit(path)
        assert fit.bounds == target["bounds"]
        assert (fit.normalise_by or fit.zero_when).endswith("_d+1")
        for day in days_of(*test):
            key = (day.isoformat(), fit.period, 1)
            if key in stored:
                assert stored[key] == fit.predict(issue_row(market, day, period=fit.period))[0], key
                compared.add(key)
        with pytest.raises(ValueError, match="give the rows as a DataFrame"):
            fit.predict(np.zeros((1, len(fit.predictors))))
    assert compared == set(stored)
    assert "zero_when" not in target or 0.0 in stored.values()


@pytest.mark.parametrize("make", [daily, hourly], ids=["day", "period"])
def test_models_trained_in_one_stack_write_the_files_of_their_own_runs(market, tmp_path, monkeypatch, make):
    """Three networks of one search share stacks: each writes the files its own run writes, value for value, and its
    records and manifest are those of a run that saves nothing."""
    trained = []
    real = groups._train_stack
    monkeypatch.setattr(
        groups, "_train_stack", lambda chunk, *args: (trained.append(len(chunk)), real(chunk, *args))[1]
    )

    def models():
        return [
            make(name=f"m{i}", refit="7D", stack="vmap", pad_to=4, lr=lr, random_state=i)
            for i, lr in enumerate([1e-2, 1e-2, 3e-3])
        ]

    arguments = dict(test=TEST, horizon=1)
    pipeline_of(models()).run(market, save_dir=str(tmp_path / "stacked"), save_weights=True, **arguments)
    assert max(trained) > 1 and groups.STATS == {"fallbacks": 0, "alone": 0}
    pipeline_of(models()).run(market, save_dir=str(tmp_path / "plain"), **arguments)
    monkeypatch.setenv(groups.TORCH_STACKS_VAR, "off")
    trained.clear()
    pipeline_of(models()).run(market, save_dir=str(tmp_path / "alone"), save_weights=True, **arguments)
    assert not trained
    for model in models():
        stacked, own = (saved_fits(tmp_path / run, model.name) for run in ("stacked", "alone"))
        names = [Path(path).name for path in stacked["path"]]
        assert names == [Path(path).name for path in own["path"]] and len(names) == (1 if make is daily else 24)
        for left, right in zip(stacked["path"], own["path"]):
            left, right = (torch.load(path, weights_only=True) for path in (left, right))
            assert left["model"] == model.name and same_payload(left, right)
        results = [ModelPipeline.results_path(tmp_path / run, model, "jsonl") for run in ("stacked", "plain", "alone")]
        assert lines(results[0]) == lines(results[1]) == lines(results[2])
        assert stored_manifest(tmp_path / "stacked", model) == stored_manifest(tmp_path / "plain", model)
        assert not (tmp_path / "plain" / f"{model.name}.weights").exists()
        stored = forecasts(tmp_path / "stacked", model)
        fit = load_fit(stacked["path"].iloc[0])
        rows = pd.concat([issue_row(market, day, period=fit.period) for day in days_of(*TEST)])
        predicted = fit.predict(rows).reshape(2, -1)
        periods = range(24) if fit.period is None else [fit.period]
        expected = [[stored[(day.isoformat(), period, 1)] for period in periods] for day in days_of(*TEST)]
        np.testing.assert_allclose(predicted, expected, rtol=1e-5, atol=1e-4)


def test_a_validation_window_s_fits_are_written_beside_the_test_s(market, tmp_path):
    model = daily(refit="1D")
    windows = dict(validation=("2023-03-13", "2023-03-14"), test=TEST, horizon=1)
    pipeline_of([model]).run(market, save_dir=str(tmp_path / "with"), save_weights=True, **windows)
    pipeline_of([model]).run(market, save_dir=str(tmp_path / "without"), **windows)
    results = [ModelPipeline.results_path(tmp_path / run, model, "jsonl") for run in ("with", "without")]
    assert lines(results[0]) == lines(results[1])
    assert stored_manifest(tmp_path / "with", model) == stored_manifest(tmp_path / "without", model)
    listing = saved_fits(tmp_path / "with", "adapter")
    assert list(listing["anchor"]) == days_of("2023-03-13", "2023-03-14") + days_of(*TEST)
    stored = forecasts(tmp_path / "with", model)
    for path in listing["path"]:
        fit = load_fit(path)
        predicted = fit.predict(issue_row(market, fit.anchor))[0]
        assert [stored[(fit.anchor.isoformat(), period, 1)] for period in range(24)] == list(predicted)


def test_a_run_of_later_days_isn_t_told_the_folder_s_fits_have_no_results(market, tmp_path):
    """They have: of the earlier days, which this run has no forecast of. The advice was to remove the folder."""
    model = daily(refit="1D")
    arguments = dict(horizon=1, save_dir=str(tmp_path), save_weights=True, allow_manifest_mismatch=True)
    pipeline_of([model]).run(market, test=("2023-03-20", "2023-03-20"), **arguments)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*holds .* fits of an earlier run")
        pipeline_of([model]).run(market, test=("2023-03-21", "2023-03-21"), **arguments)
    assert list(saved_fits(tmp_path, "adapter")["anchor"]) == days_of(*TEST)


def test_a_parquet_run_extended_to_more_days_adds_their_fits(market, tmp_path):
    model = daily(refit="1D")
    arguments = dict(horizon=1, save_dir=str(tmp_path), save_format="parquet", save_weights=True)
    pipeline_of([model]).run(market, test=("2023-03-20", "2023-03-20"), **arguments)
    (first,) = saved_fits(tmp_path, "adapter")["path"]
    before = (Path(first).read_bytes(), Path(first).stat().st_mtime_ns)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # results and fits of one run: nothing to warn about
        pipeline_of([model]).run(market, test=TEST, allow_manifest_mismatch=True, **arguments)
    assert list(saved_fits(tmp_path, "adapter")["anchor"]) == days_of(*TEST)
    assert (Path(first).read_bytes(), Path(first).stat().st_mtime_ns) == before


def test_a_run_whose_results_and_fits_are_not_of_one_run_warns(market, tmp_path):
    """Results stored without weights aren't fitted again for them, and fits whose results are gone stay beside new
    ones."""
    model = daily(refit="1D")
    run_saved(model, market, tmp_path, horizon=1, save_weights=False)
    with pytest.warns(UserWarning, match="48 forecasts are stored already") as caught:
        run_saved(model, market, tmp_path, horizon=1)
    assert saved_fits(tmp_path, "adapter").empty
    assert [w.filename for w in caught if "stored already" in str(w.message)] == [__file__]
    run_saved(model, market, tmp_path / "again", horizon=1)
    results = ModelPipeline.results_path(tmp_path / "again", model, "jsonl")
    results.unlink()
    manifest_path(results).unlink()
    with pytest.warns(UserWarning, match="holds 2 fits of an earlier run"):
        run_saved(model, market, tmp_path / "again", horizon=1)


@pytest.mark.parametrize("stacked", [False, True], ids=["alone", "stacked"])
def test_a_file_that_can_t_be_written_stops_the_run(market, tmp_path, stacked):
    """Not a skipped forecast: the results would lack days that the network did forecast."""
    models = [daily(name=f"m{i}", refit="1D", stack="vmap", pad_to=4, random_state=i) for i in range(1 + stacked)]
    (tmp_path / "m0.weights").write_text("a file where the directory should be")
    with pytest.raises(RuntimeError, match="m0: can't write a fit's weights"):
        pipeline_of(models).run(market, test=TEST, horizon=1, save_dir=str(tmp_path), save_weights=True)
    results = ModelPipeline.results_path(tmp_path, models[0], "jsonl")
    assert not results.exists() or not lines(results)


def test_a_model_with_a_fit_of_its_own_is_refused_before_anything_runs(market, tmp_path):
    own = OwnFit(DAY, hidden=[8], name="own", **FAST)
    patched = daily(name="patched")
    patched._members_out = lambda fitted, rows: None
    for model in (own, patched):
        with pytest.raises(ValueError, match="a saved fit wouldn't give this model's forecasts"):
            pipeline_of([daily(name="plain"), model]).run(
                market, test=TEST, horizon=1, save_dir=str(tmp_path / "out"), save_weights=True
            )
    assert not (tmp_path / "out").exists()
    run_saved(own, market, tmp_path / "off", horizon=1, save_weights=False)  # without the files it runs as ever


@pytest.fixture
def workflow_yaml(tmp_path, market):
    """A workflow over a CSV of the price: an OLS and a small network, their predictors its lags."""
    prices = market["price"].tz_convert("UTC")
    frame = pd.DataFrame({"datetime": prices.index.strftime("%Y-%m-%d %H:%M:%S"), "price": prices.to_numpy()})
    frame.to_csv(tmp_path / "prices.csv", index=False)
    predictors = ["price_d-1", "price_d-7"]
    network = {"predictors": predictors, "hidden": [4], "name": "net", **FAST, "seeds": 1, "refit": "7D"}

    def write(models=("ols", "net"), **model_pipeline):
        known = {
            "ols": {"class": "OLSModel", "params": {"predictors": predictors, "training_window": 28, "name": "ols"}},
            "net": {"class": "MLPHourlyModel", "params": network},
        }
        config = {
            "data_pipeline": {
                "start": "2023-01-02",
                "end": "2023-04-10",
                "sources": [{"class": "CsvSource", "params": {"file_path": str(tmp_path / "prices.csv")}}],
                "transformers": [
                    {"class": "TimezoneTransformer", "params": {"target_tz": "Europe/Warsaw"}},
                    {"class": "LagTransformer", "params": {"columns": ["price"], "lags": [1, 7], "freq": "day"}},
                ],
            },
            "model_pipeline": {
                "test_start": TEST[0],
                "test_end": TEST[1],
                "target": "price",
                "horizon": 1,
                "save_dir": str(tmp_path / "results"),
                "save_weights": True,
                "models": [known[name] for name in models],
                "evaluators": [{"class": "MAEEvaluator", "params": {}}],
                **model_pipeline,
            },
        }
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    return write


def test_an_array_task_writes_its_networks_fits_and_one_without_a_network_none(tmp_path, workflow_yaml):
    for index in (0, 1):
        workflow = Workflow.load(workflow_yaml())
        workflow.model_index = index
        workflow.run()
    results = tmp_path / "results"
    assert [path.name for path in results.glob("*.weights")] == ["net.weights"]
    assert list(saved_fits(results, "net")["period"]) == list(range(24))
    assert set(Workflow.load(workflow_yaml()).report().refs) == {"ols", "net"}  # the merge reads past the folder


@pytest.mark.parametrize("model_index", [None, 0], ids=["whole", "array"])
def test_a_workflow_without_a_network_is_refused_before_its_data_is_fetched(workflow_yaml, monkeypatch, model_index):
    monkeypatch.setattr(Workflow, "_run_data", lambda *args: pytest.fail("the data ran before the check"))
    workflow = Workflow.load(workflow_yaml(models=["ols"]))
    workflow.model_index = model_index
    with pytest.raises(ValueError, match="none of the models"):
        workflow.run()


def test_importing_the_package_and_the_reader_imports_no_torch():
    code = (
        "import sys, epftoolbox2, epftoolbox2.models.saved_fits; from epftoolbox2.models import load_fit, saved_fits; "
        "assert saved_fits('nowhere').empty; assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
