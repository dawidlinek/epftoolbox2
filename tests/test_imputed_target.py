"""A target cell filled by an `ImputeTransformer` is missing for a run: no actual, no training target, no input named as the
target (`epftoolbox2._imputed.without_filled`).

A frame can have rows ahead of its price: a live frame always, a backtest's in an outage. The imputer fills them, since whether a
cell is filled depends on nothing later, and a forecast scored against a filled price, or trained on one, is a wrong number that
looks fine. So the oracle here is the frame that was never imputed: on every way a frame enters the package (a model's `run`,
`ModelPipeline.run` over one frame and over zones, `forecast`, `refit`, `verify`, the probes, `explain`, `monitor`, a report) the
imputed frame must give its records, to the bit.
"""

import json
from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest

from epftoolbox2._imputed import filled_tail, imputed_flag, without_filled
from epftoolbox2.clock import FakeClock, use_clock
from epftoolbox2.data.transformers import ImputeTransformer, LagTransformer
from epftoolbox2.evaluators import MAEEvaluator
from epftoolbox2.information_set import Availability, InformationSet, leakage_probe, positive_control
from epftoolbox2.models import HistGBModel, LEARModel, NaiveModel, OLSModel, _engine_worker
from epftoolbox2.models._pooled import _pooled_init, _pooled_worker_init
from epftoolbox2.models._worker import _pool_init, _worker_init
from epftoolbox2.models.pooled import PooledModel
from epftoolbox2.models.residual import ResidualModel
from epftoolbox2.pipelines import ModelPipeline
from epftoolbox2.results import ManifestMismatchError
from tests.models.test_history import FakeFoundation
from tests.synthetic import PREDICTORS, calendar_shift, make_market_data

pytestmark = pytest.mark.usefixtures("no_network")

ZONE = "Europe/Warsaw"
GAP = "2023-03-08"  # the first day without a price: the frame's rows go on for two weeks
TEST = ("2023-03-04", "2023-03-10")  # days before the gap, at its edge and inside it
ISSUE = "2023-03-08"  # the price of the issue day itself is missing
INFO = InformationSet(
    "14:00",
    ZONE,
    rules={
        "load": Availability.published("10:00", 10),
        "wind": Availability.published("10:00", 10),
        "is_weekend": Availability.static(),
        "is_weekday": Availability.static(),
        "price": Availability.published("13:00", 1),
    },
)
IMPUTERS = {
    "ffill": dict(method="ffill"),
    "previous-day-2D": dict(method="previous_day", limit="2D"),
}
_IN_PROCESS = {
    _pool_init: _worker_init,
    _pooled_init: _pooled_worker_init,
    _engine_worker._engine_init: _engine_worker._engine_load,
}


class InProcessPool:
    """Stands in for the worker pools, whose start is most of these tests' time."""

    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
        _IN_PROCESS.get(initializer, initializer)(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def submit(self, task, *args):
        future = Future()
        try:
            future.set_result(task(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass


@pytest.fixture(autouse=True)
def in_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")
    for module in ("models.base", "models._engine", "models._fits", "models._pooled"):
        monkeypatch.setattr(f"epftoolbox2.{module}.ProcessPoolExecutor", InProcessPool)


def market(gap=GAP, seed=3, tz=ZONE):
    """The price ends the day before `gap`, and so does `price_d-1` a day later; every other column goes on."""
    data = make_market_data(start="2023-01-20", days=61, horizon=2, noise=5.0, seed=seed, tz=tz)
    data.loc[data.index >= pd.Timestamp(gap, tz=tz), "price"] = np.nan
    data["price_d-1"] = calendar_shift(data["price"], -1)
    return data


RAW = market()
NOON = market(f"{GAP} 12:00")
FILLED = {name: ImputeTransformer("price", **how).transform(RAW) for name, how in IMPUTERS.items()}


def by_price(ctx):
    """A list chosen by a price the function reads: that of the issue day at the forecast's period."""
    return PREDICTORS if np.nan_to_num(ctx.value("price")) > 80 else PREDICTORS[:2]


MODELS = {
    # `price` is an input under the target's own name: today's price, out yesterday at 13:00.
    "ols": lambda: OLSModel(PREDICTORS + ["price"], training_window=21, name="ols"),
    "published": lambda: OLSModel(PREDICTORS, training_window=21, name="published", newest_target="published"),
    "refit": lambda: OLSModel(PREDICTORS, training_window=21, name="refit", refit="7D"),
    "function": lambda: OLSModel(by_price, training_window=21, name="function"),
    "lear": lambda: LEARModel(PREDICTORS + ["price_d-1"], training_window=21, name="lear"),
    "hgb": lambda: HistGBModel(PREDICTORS, training_window=21, name="hgb", max_iter=5),
    "naive": lambda: NaiveModel(["price"], name="naive"),
    "residual": lambda: ResidualModel(
        NaiveModel(["price"], name="base"),
        OLSModel(PREDICTORS, training_window=14, name="learner"),
        name="residual",
        warmup="2023-02-10",
    ),
}


def pipeline(*names, engine="on", info=INFO):
    out = ModelPipeline(information_set=info, engine=engine).add_evaluator(MAEEvaluator())
    for name in names:
        out.add_model(MODELS[name]())
    return out


def records(ref):
    """Every record of a ref as text, sorted: predictions, actuals, coefficients and skips to the bit."""
    return sorted(json.dumps(record, sort_keys=True) for record in ref.iter_records())


def assert_same_reports(ours, theirs):
    assert set(ours.refs) == set(theirs.refs)
    for name in theirs.refs:
        assert records(ours.refs[name]) == records(theirs.refs[name]), name
    pd.testing.assert_frame_equal(ours.summary(), theirs.summary(), check_exact=True)
    pd.testing.assert_frame_equal(ours.forecast_counts(), theirs.forecast_counts(), check_exact=True)


# --- a backtest ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("imputer", IMPUTERS)
@pytest.mark.parametrize("engine", ["on", "off"])
def test_filling_the_target_s_tail_changes_nothing_of_a_backtest(imputer, engine):
    """Every family at once: the forecasts, the actuals, the skips, the metrics and the counts are those of the raw frame."""
    names = list(MODELS) if engine == "on" else ["ols", "published", "lear", "naive"]
    raw = pipeline(*names, engine=engine).run(RAW, *TEST, horizon=2)
    filled = pipeline(*names, engine=engine).run(FILLED[imputer], *TEST, horizon=2)
    assert_same_reports(filled, raw)
    # The test means something only if the gap is in reach of actuals, of issue rows and of what trains.
    counts = raw.forecast_counts().set_index("model")["missing"]
    assert counts["ols"] > 0 and counts["naive"] > 0
    target_dates = {r["target_date"] for r in raw.refs["published"].iter_records() if pd.notna(r["actual"])}
    assert max(target_dates) < GAP < TEST[1]


@pytest.mark.parametrize("name", ["published", "function", "naive", "residual"])
def test_a_model_s_own_run_reads_the_same_frame(name):
    raw = MODELS[name]().run(RAW, *TEST, horizon=2, information_set=INFO, availability="warn", warn_listing=False)
    run = MODELS[name]().run(
        FILLED["ffill"], *TEST, horizon=2, information_set=INFO, availability="warn", warn_listing=False
    )
    assert records(run) == records(raw)


def test_filled_inputs_make_forecasts_and_no_actuals():
    """The imputer before the lag, as documented: `price_d-1` is filled after the last price and gives forecasts the raw frame has
    none for. None of them is scored: the MAE is that of the days with a price."""

    def features(frame):
        return LagTransformer(["price"], lags=[1], freq="day").transform(frame.drop(columns="price_d-1"))

    def report(frame):
        model = OLSModel(PREDICTORS + ["price_d-1"], training_window=21, name="m")
        return ModelPipeline().add_model(model).add_evaluator(MAEEvaluator()).run(frame, *TEST, horizon=1)

    raw, filled = report(features(RAW)), report(features(FILLED["ffill"]))
    counts = {name: r.forecast_counts().iloc[0] for name, r in (("raw", raw), ("filled", filled))}
    # `price_d-1` is empty on 9 and 10 March: 48 forecasts more, for 10 and 11 March, which have no price.
    assert (counts["raw"]["planned"], counts["raw"]["missing"]) == (168, 48)
    assert (counts["filled"]["planned"], counts["filled"]["missing"]) == (168, 0)
    assert filled.summary()["MAE"].tolist() == raw.summary()["MAE"].tolist()
    by_key = {(r["run_date"], r["hour"]): r for r in raw.refs["m"].iter_records() if r.get("prediction") is not None}
    for record in filled.refs["m"].iter_records():
        assert pd.isna(record["actual"]) == (record["target_date"] >= GAP), record
        held = by_key.get((record["run_date"], record["hour"]))
        assert held is None or held["prediction"] == record["prediction"]


def with_a_gap(first="2023-03-01", last="2023-03-01"):
    """A market whose price is missing from `first` to `last`, with real ones after."""
    data = make_market_data(start="2023-01-20", days=61, horizon=2, noise=5.0, seed=3)
    data.loc[first:last, "price"] = np.nan
    data["price_d-1"] = calendar_shift(data["price"], -1)
    return data


@pytest.mark.parametrize("name", [name for name in MODELS if name != "residual"])
def test_a_filled_gap_with_a_price_after_it_changes_nothing_of_a_backtest(name):
    """It used to train and to be scored against: a run is that of the frame that was never imputed."""
    data = with_a_gap()
    filled = ImputeTransformer("price", method="previous_day").transform(data)
    assert filled["price"].notna().all()
    raw, run = (pipeline(name).run(frame, "2023-02-27", "2023-03-04", horizon=2) for frame in (data, filled))
    assert_same_reports(run, raw)
    actuals = {r["target_date"]: r["actual"] for r in run.refs[name].iter_records()}
    assert pd.isna(actuals["2023-03-01"]) and pd.notna(actuals["2023-03-02"])


def test_a_day_inside_a_gap_is_forecast_alike_live_and_in_a_backtest():
    """The price of 1 and 2 March is missing and filled. Issued on 2 March, the frame of that day has nothing real after the gap,
    a later backtest's has. Both train on the same rows; they used to differ in all 24 forecasts, by up to 6.2 EUR/MWh."""
    raw = with_a_gap("2023-03-01", "2023-03-02")
    imputer = ImputeTransformer("price", method="previous_day")
    whole, live = imputer.transform(raw), imputer.transform(raw.loc[:"2023-03-02"])

    def forecasts(frame):
        ref = OLSModel(PREDICTORS, training_window=21, name="m").run(frame, "2023-03-02", "2023-03-02", horizon=1)
        return {r["hour"]: r["prediction"] for r in ref.iter_records()}

    backtest = forecasts(whole)
    assert len(backtest) == 24 and backtest == forecasts(live)


def as_before(monkeypatch):
    """Runs under the rule before: filled target cells with a real value after them are prices."""

    def only_the_tail(data, target):
        if isinstance(data, dict):
            return {zone: only_the_tail(frame, target) for zone, frame in data.items()}
        tail = filled_tail(data, target)
        return data.assign(**{target: data[target].mask(tail)}) if tail.any() else data

    monkeypatch.setattr("epftoolbox2.models.base.without_filled", only_the_tail)
    monkeypatch.setattr("epftoolbox2.pipelines.model_pipeline.without_filled", only_the_tail)


@pytest.mark.parametrize("save_format", ["jsonl", "parquet"])
@pytest.mark.parametrize("name", ["ols", "published", "refit", "function", "lear", "naive", "residual"])
def test_results_scored_against_a_filled_target_are_not_resumed(name, save_format, monkeypatch, tmp_path):
    """The gap comes after the last issue day, where the data hash of a plain run doesn't reach: only the stored actuals show
    that they were filled prices. They used to stay in the file beside the actuals of the rule now."""
    if (name, save_format) == ("residual", "parquet"):
        pytest.skip("a ResidualModel's records have no Parquet columns")
    data = ImputeTransformer("price", method="previous_day").transform(with_a_gap("2023-03-03", "2023-03-03"))

    def run(frame):
        return pipeline(name).run(
            frame, "2023-02-27", "2023-03-02", horizon=2, save_dir=str(tmp_path), save_format=save_format
        )

    with monkeypatch.context() as patch:
        as_before(patch)
        stored = run(data)
    assert not any(pd.isna(r["actual"]) for r in stored.refs[name].iter_records() if "actual" in r)
    with pytest.raises(ManifestMismatchError, match="stored forecast\\(s\\) hold another `actual`"):
        run(data)


def test_pooled_results_scored_against_a_filled_target_are_not_resumed(monkeypatch, tmp_path):
    gap = ImputeTransformer("price", method="previous_day").transform(with_a_gap("2023-03-03", "2023-03-03"))
    frames = {"PL": gap, "DE": make_market_data(start="2023-01-20", days=61, horizon=2, noise=5.0, seed=5)}

    def run():
        out = ModelPipeline(information_set=INFO)
        out.add_model(PooledModel(OLSModel(PREDICTORS, training_window=21), name="pooled"))
        return out.run(frames, "2023-02-27", "2023-03-02", horizon=2, save_dir=str(tmp_path))

    with monkeypatch.context() as patch:
        as_before(patch)
        run()
    with pytest.raises(ManifestMismatchError, match="stored forecast\\(s\\) hold another `actual`"):
        run()


@pytest.mark.parametrize("save_format", ["jsonl", "parquet"])
def test_results_with_a_gap_in_the_target_resume(save_format, tmp_path):
    data = ImputeTransformer("price", method="previous_day").transform(with_a_gap("2023-03-03", "2023-03-03"))
    first, again = (
        pipeline("ols").run(
            data, "2023-02-27", "2023-03-02", horizon=2, save_dir=str(tmp_path), save_format=save_format
        )
        for _ in range(2)
    )
    assert any(pd.isna(r["actual"]) for r in first.refs["ols"].iter_records())
    assert records(again.refs["ols"]) == records(first.refs["ols"])


def test_a_resume_reads_no_record_for_a_complete_target(monkeypatch, tmp_path):
    whole = make_market_data(start="2023-01-20", days=61, horizon=2, noise=5.0, seed=3)
    pipeline("ols").run(whole, "2023-02-27", "2023-03-02", horizon=2, save_dir=str(tmp_path / "whole"))
    # A shorter frame that ends before the last targets: nothing is known against what is stored.
    pipeline("ols").run(
        whole.loc[:"2023-03-02"], "2023-02-27", "2023-03-02", horizon=2, save_dir=str(tmp_path / "whole")
    )

    def fail(*args, **kwargs):
        raise AssertionError("a complete target has nothing to compare")

    monkeypatch.setattr("epftoolbox2.models.base.check_stored_lists", fail)
    pipeline("ols").run(whole, "2023-02-27", "2023-03-02", horizon=2, save_dir=str(tmp_path / "whole"))


def test_a_filled_hole_of_an_input_is_not_published_whatever_follows_it():
    """`ctx.published` inside a gap: the list a backtest uses is the one the day's own frame gives."""
    raw = with_a_gap()
    raw.loc["2023-03-05", "wind_d+1"] = np.nan
    imputer = ImputeTransformer("wind_d+1")
    lists = []
    for frame in (raw, imputer.transform(raw), imputer.transform(raw.loc[:"2023-03-05"])):
        model = OLSModel(with_wind_when_out, training_window=21, name="m")
        ref = (
            ModelPipeline(information_set=INFO)
            .add_model(model)
            .run(frame, "2023-03-05", "2023-03-05", horizon=1)
            .refs["m"]
        )
        lists.append(sorted((r["hour"], r["list_hash"], r["prediction"]) for r in ref.iter_records()))
    assert lists[0] == lists[1] == lists[2] and len(lists[0]) == 24


@pytest.mark.parametrize("suffix", ["", "_filled", "_imputed"])
def test_the_flag_is_found_whatever_the_suffix(suffix):
    """The flag of a series the imputer wrote is that series' name with `_imputed`, so a run finds it from its target's name. A
    filled price that is itself called `price_imputed` is no flag of `price`."""
    target = f"price{suffix}"
    data = ImputeTransformer("price", suffix=suffix).transform(RAW)
    assert imputed_flag(data, target) == f"{target}_imputed"
    ref = OLSModel(PREDICTORS, training_window=21, name="m").run(data, *TEST, target=target, horizon=1)
    raw = OLSModel(PREDICTORS, training_window=21, name="m").run(RAW, *TEST, horizon=1)
    assert records(ref) == records(raw)
    if suffix:  # the column the imputer left alone
        assert imputed_flag(data, "price") is None
        left = OLSModel(PREDICTORS, training_window=21, name="m").run(data, *TEST, horizon=1)
        assert records(left) == records(raw)


def test_a_resume_of_results_of_the_raw_frame_accepts_the_filled_one(tmp_path):
    """The manifest's data hashes are of the frame the run reads."""
    first = pipeline("published", "lear").run(RAW, *TEST, horizon=1, save_dir=str(tmp_path))
    again = pipeline("published", "lear").run(FILLED["ffill"], *TEST, horizon=1, save_dir=str(tmp_path))
    assert_same_reports(again, first)
    fresh = pipeline("published", "lear").report(str(tmp_path), *TEST, data=FILLED["ffill"], horizon=1)
    assert fresh.source_data["price"].last_valid_index() == RAW["price"].last_valid_index()


def test_zones_and_a_pooled_model_read_each_zone_s_frame_so(tmp_path):
    zones = {"PL": RAW, "DE": market("2023-03-06", seed=5, tz="Europe/Berlin")}
    filled = {zone: ImputeTransformer("price").transform(frame) for zone, frame in zones.items()}

    def report(frames):
        out = ModelPipeline(information_set=INFO).add_evaluator(MAEEvaluator())
        out.add_model(PooledModel(OLSModel(PREDICTORS, training_window=21), name="pooled"))
        out.add_model(MODELS["published"]()).add_model(MODELS["naive"]())
        return out.run(data=frames, test_start=TEST[0], test_end=TEST[1], horizon=1)

    ours, theirs = report(filled), report(zones)
    for zone in zones:
        assert_same_reports(ours.zones[zone], theirs.zones[zone])


# --- live ----------------------------------------------------------------------------------------------------------------------


class Source:
    """A data pipeline whose last step fills `column`, which arrives at `arrives` on the clock."""

    timezone = ZONE
    last_refresh = None

    def __init__(self, column, arrives=None):
        self.column, self.arrives = column, arrives

    def run(self, start, end, **options):
        from epftoolbox2._clock import current_clock

        frame = RAW.copy()
        if self.arrives is None or current_clock().now() < self.arrives:
            frame.loc[frame.index >= pd.Timestamp(ISSUE, tz=ZONE), self.column] = np.nan
        return ImputeTransformer(self.column).transform(frame)


@pytest.mark.parametrize("stored", [False, True], ids=["inline", "stored-fits"])
def test_a_live_forecast_reads_no_filled_price(tmp_path, stored):
    names = ("published", "refit", "lear", "function")
    now = FakeClock(pd.Timestamp("2023-03-08 13:30", tz=ZONE))
    results = {}
    with use_clock(now):
        for name, data in (("raw", RAW), ("filled", FILLED["ffill"]), ("source", Source("price"))):
            live = tmp_path / name
            if stored:
                fits = RAW if name == "raw" else FILLED["ffill"]
                pipeline(*names).refit(fits, live, issue=ISSUE, horizon=2)
            results[name] = pipeline(*names).forecast(data, ISSUE, live, horizon=2)
    for name in ("filled", "source"):
        for model in names:
            ours, theirs = (
                sorted(
                    json.dumps({k: v for k, v in r.items() if k not in ("snapshot", "issued_at")}, sort_keys=True)
                    for r in results[which].records[model]
                )
                for which in (name, "raw")
            )
            assert ours == theirs, (name, model)
    assert len(results["raw"].records["published"]) == 48


def test_what_a_live_call_stores_is_of_the_frame_it_read(tmp_path):
    """The inputs a revision keeps and the training days a stored fit says it lacked: the filled price is in neither."""
    names, day, stored, inputs = ("ols", "published"), "2023-03-10", {}, {}
    with use_clock(FakeClock(pd.Timestamp(f"{day} 13:30", tz=ZONE))):
        for name, fitted, data in (
            ("raw", RAW, RAW),
            ("filled", FILLED["ffill"], FILLED["ffill"]),
            ("source", FILLED["ffill"], Source("price")),
        ):
            live = tmp_path / name
            pipeline(*names).refit(fitted, live, issue=day, horizon=1)
            pipeline(*names).forecast(data, day, live, horizon=1)
            stored[name] = [json.loads(path.read_text()) for path in sorted(live.rglob("fit.json"))]
            (snapshot,) = live.rglob("inputs.parquet")
            inputs[name] = pd.read_parquet(snapshot)
    assert inputs["raw"]["price"].isna().all()
    assert [fit["incomplete"] for fit in stored["raw"]] == [["2023-03-09"], ["2023-03-10"]]  # "d-1" and "published"
    for name in ("filled", "source"):
        pd.testing.assert_frame_equal(inputs[name], inputs["raw"])
        assert stored[name] == stored["raw"]


def test_wait_for_is_not_satisfied_by_a_filled_value(tmp_path):
    """`load_d+1` isn't out yet and the imputer has filled it: the call goes on polling until the value itself is in."""
    source = Source("load_d+1", arrives=pd.Timestamp("2023-03-08 10:12", tz=ZONE))
    p = ModelPipeline(information_set=INFO).add_model(OLSModel(PREDICTORS, training_window=21, name="m"))
    with use_clock(FakeClock(pd.Timestamp("2023-03-08 09:50", tz=ZONE))):
        result = p.forecast(source, ISSUE, None, horizon=1, wait_for={"load_d+1": "10:45"}, poll="10min")
        raw = p.forecast(RAW, ISSUE, None, horizon=1)
    assert [poll["lacking"].get("load_d+1", 0) for poll in result.waits] == [24, 24, 24, 0]
    assert result.waits[-1]["outcome"] == "in"
    assert len(raw.records["m"]) == 24
    assert [r["prediction"] for r in result.records["m"]] == [r["prediction"] for r in raw.records["m"]]


def with_wind_when_out(ctx):
    return PREDICTORS if ctx.published("wind_d+{horizon}") else [name for name in PREDICTORS if "wind" not in name]


def test_a_filled_value_is_not_published():
    """`ctx.published` says whether a value is in: the wind forecast that isn't is filled, and the list without it is used, as on
    the frame that was never filled."""
    late = RAW.copy()
    late.loc[ISSUE:, "wind_d+1"] = np.nan
    lists = {}
    for name, frame in (("raw", late), ("filled", ImputeTransformer("wind_d+1").transform(late)), ("in", RAW)):
        model = OLSModel(with_wind_when_out, training_window=21, name="m")
        result = ModelPipeline(information_set=INFO).add_model(model).forecast(frame, ISSUE, None, horizon=1)
        lists[name] = [(r["list_hash"], r["prediction"]) for r in result.records["m"]]
    assert lists["filled"] == lists["raw"]
    assert not {hash_ for hash_, _ in lists["in"]} & {hash_ for hash_, _ in lists["raw"]}


def test_the_monitor_scores_against_no_filled_price(tmp_path):
    p = pipeline("published", "naive")
    for day in ("2023-03-06", "2023-03-07", "2023-03-08"):
        with use_clock(FakeClock(pd.Timestamp(f"{day} 13:30", tz=ZONE))):
            p.forecast(RAW, day, tmp_path, horizon=1)
    with use_clock(FakeClock(pd.Timestamp("2023-03-10 14:00", tz=ZONE))):
        # No deadline was given, so none of them counts under the default cut-off.
        raw = p.monitor(RAW, tmp_path, windows=(7,), cutoff=None).tables()
        filled = p.monitor(FILLED["ffill"], tmp_path, windows=(7,), cutoff=None).tables()
    pd.testing.assert_frame_equal(filled, raw, check_exact=True)
    # The forecasts of 8 and 9 March wait for a price; that of 7 March has one.
    counts = raw.set_index("member")
    assert counts.loc["published", ["forecasts", "unscored"]].tolist() == [24, 48]


# --- verify, the probes and explain ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("through", ["run", "serve"])
def test_verify_checks_the_run_the_frame_gives(through):
    """On an issue day whose own price is filled, with a function that reads it and a model that would train on it: the same
    checks, none failing, as on the raw frame."""
    ours, theirs = (
        pipeline("function", "published").verify(frame, "2023-03-07", ISSUE, horizon=1, days=2, through=through)
        for frame in (FILLED["ffill"], RAW)
    )
    theirs.assert_ok()
    pd.testing.assert_frame_equal(ours.table(), theirs.table())


class Reads(OLSModel):
    """Keeps what its runs were given: the target's name, and its values from the gap on."""

    given = []

    def run(self, data, *args, target="price", **kwargs):
        self.given.append((target, data[target].loc[GAP:]))
        return super().run(data, *args, target=target, **kwargs)


@pytest.mark.parametrize("rebuilt", [False, True], ids=["frame", "rebuild"])
def test_verify_copies_no_filled_price_into_its_label(rebuilt, monkeypatch):
    """A target that is an input too is copied under another name for the probes to train on, and the copy has no flag column: it is
    made from the frame without the filled tail, whoever built that frame."""
    monkeypatch.setattr(Reads, "given", [])
    how = {"rebuild": lambda frame: ImputeTransformer("price").transform(frame)} if rebuilt else {}
    p = ModelPipeline(information_set=INFO).add_model(Reads(PREDICTORS + ["price"], training_window=21, name="m"))
    p.verify(RAW if rebuilt else FILLED["ffill"], "2023-03-06", "2023-03-06", horizon=1, days=1, **how).assert_ok()
    copies = [values for target, values in Reads.given if target == "price__as_target"]
    unperturbed = [values for values in copies if not (values > 1e5).any()]
    assert unperturbed and all(values.isna().all() for values in unperturbed)


@pytest.mark.parametrize("name", ["function", "published", "ols"])
def test_a_probe_perturbs_the_frame_its_runs_read(name):
    """Noise on a filled price would land where no run looks: the control would count it as perturbed, and the probe miss a read of
    a missing cell. Both give the raw frame's result, to the bit. The price stops at noon of the issue day, so a model that reads
    it has the morning's forecasts."""
    raw, filled = NOON, ImputeTransformer("price").transform(NOON)
    how = dict(horizon=1, columns=list(RAW.columns))  # the flag has no rule
    for check in (leakage_probe, positive_control):
        expected = check(MODELS[name], raw, ISSUE, INFO, **how)
        assert vars(check(MODELS[name], filled, ISSUE, INFO, **how)) == vars(expected)
    assert "price" in leakage_probe(MODELS[name], raw, ISSUE, INFO, **how).perturbed


class Peeks(OLSModel):
    """Adds the price two days ahead, where there is one, to its load: a look-ahead."""

    def run(self, data, *args, target="price", **kwargs):
        ahead = calendar_shift(data[target], 2).fillna(0.0)
        return super().run(data.assign(load=data["load"] + ahead), *args, target=target, **kwargs)


def test_a_probe_finds_a_look_ahead_into_the_filled_rows():
    """The noise is on rows whose price was filled. Taken out after it, not before, the noise would go too, and the leak with it."""
    how = dict(horizon=1, columns=list(RAW.columns))
    model = Peeks(PREDICTORS + ["load"], training_window=21, name="m")
    raw, filled = (leakage_probe(model, frame, ISSUE, INFO, **how) for frame in (RAW, FILLED["ffill"]))
    assert len(raw.changed) == 24
    assert vars(filled) == vars(raw)


def test_the_control_of_a_history_model_perturbs_no_filled_price():
    """A model that reads the target's past has it perturbed as an input. Noise on filled prices alone, which no run reads, would
    move nothing and call the series one the probe can't reach."""
    raw = market("2023-03-07")  # the freshest prices, those of the issue day and the day before, are out of reach
    model = FakeFoundation(known_ahead=("load",), name="FM", newest_target="published")
    how = dict(horizon=1, columns=["price", "load"])
    expected = positive_control(model, raw, ISSUE, INFO, **how)
    assert vars(positive_control(model, ImputeTransformer("price").transform(raw), ISSUE, INFO, **how)) == vars(
        expected
    )
    assert expected.moved and expected.blind == []


def test_a_probe_with_an_imputer_to_rebuild_plans_on_the_frame_it_runs():
    """The rebuilt frame is imputed, and the function's list is planned from it as the run reads it."""

    def rebuild(frame):
        return ImputeTransformer("price").transform(frame)

    how = dict(horizon=1, columns=[name for name in RAW.columns if name != "price"])
    for check in (leakage_probe, positive_control):
        raw = check(MODELS["function"], RAW, ISSUE, INFO, **how)
        assert vars(check(MODELS["function"], RAW, ISSUE, INFO, rebuild=rebuild, **how)) == vars(raw)


def test_verify_over_zones_perturbs_what_a_pooled_model_reads():
    zones = {"PL": NOON, "DE": market("2023-03-08 06:00", seed=5, tz="Europe/Berlin")}
    filled = {zone: ImputeTransformer("price").transform(frame) for zone, frame in zones.items()}

    def verified(frames):
        p = ModelPipeline(information_set=INFO)
        p.add_model(PooledModel(OLSModel(PREDICTORS + ["price"], training_window=21), name="pooled"))
        return p.verify(frames, ISSUE, ISSUE, horizon=1, days=1)

    ours, theirs = verified(filled), verified(zones)
    pd.testing.assert_frame_equal(ours.table(), theirs.table())
    for own, raw in zip(ours.checks, theirs.checks, strict=True):
        assert vars(own.probe) == vars(raw.probe) and vars(own.control) == vars(raw.control)
        assert raw.probe.forecasts > 0 and raw.control.moved


def test_explain_plans_on_the_run_s_frame():
    days = ("2023-03-06", "2023-03-09")
    raw = pipeline("function").explain(RAW, "function", test=days, horizon=1, echo=False)
    filled = pipeline("function").explain(FILLED["ffill"], "function", test=days, horizon=1, echo=False)
    assert set(raw) == set(filled)
    for table in raw:
        pd.testing.assert_frame_equal(filled[table], raw[table])


# --- the helper ------------------------------------------------------------------------------------------------------------------


def frame_of(price, flag=None, name="price_imputed"):
    index = pd.date_range("2024-01-01", periods=len(price), freq="1h", tz=ZONE)
    out = pd.DataFrame({"price": price}, index=index)
    if flag is not None:
        out[name] = flag
    return out


def test_filled_cells_are_missing_and_unflagged_and_the_caller_s_frame_is_untouched():
    frame = frame_of([1.0, 1.0, 3.0, 3.0, 3.0], [0, 1, 0, 1, 1])
    before = frame.copy(deep=True)
    out = without_filled(frame, "price")
    np.testing.assert_array_equal(out["price"], [1.0, np.nan, 3.0, np.nan, np.nan])
    assert out["price_imputed"].tolist() == [0, 0, 0, 0, 0]
    assert filled_tail(frame, "price").tolist() == [False, False, False, True, True]  # what a wait still waits for
    pd.testing.assert_frame_equal(frame, before)
    assert without_filled(out, "price") is out  # a second reading is of the same object
    shuffled = without_filled(frame.iloc[[3, 0, 4, 2, 1]], "price").sort_index()  # by the instants, not the order
    pd.testing.assert_frame_equal(shuffled, out, check_freq=False)


@pytest.mark.parametrize(
    "frame",
    [
        frame_of([1.0, 2.0, 3.0]),
        frame_of([1.0, 2.0, 3.0], [0, 0, 0]),
        frame_of([1.0, 1.0, np.nan], [0, 0, 0]),
        frame_of([50.0, 60.0, 60.0], [50.0, 60.0, 60.0]),  # a filled price series by that name, not flags
        frame_of([50.0, 60.0, 60.0], ["no", "yes", "yes"]),
    ],
    ids=["no-flag", "nothing-filled", "left-missing", "a-series", "text"],
)
def test_a_frame_with_no_filled_target_is_returned_itself(frame):
    assert without_filled(frame, "price") is frame
    zones = {"a": frame, "b": frame}
    assert without_filled(zones, "price") is zones


def test_a_filled_series_of_values_from_0_to_1_is_told_from_a_flag_by_its_own_flag():
    """A capacity factor filled with `suffix="_imputed"`: `cf_imputed` lies between 0 and 1 and is no flag of `cf`."""
    raw = frame_of([0.5, 0.6, np.nan]).rename(columns={"price": "cf"})
    data = ImputeTransformer("cf", suffix="_imputed").transform(raw)
    assert imputed_flag(data, "cf") is None and imputed_flag(data, "cf_imputed") == "cf_imputed_imputed"
    assert without_filled(data, "cf") is data
    assert without_filled(data, "cf_imputed")["cf_imputed"].notna().tolist() == [True, True, False]


def test_a_frame_with_filled_values_alone_has_no_target():
    out = without_filled(frame_of([3.0, 3.0], [1, 1]), "price")
    assert out["price"].isna().all()


@pytest.mark.parametrize(
    "flag", [[False, True, True], [0.0, 0.25, 1.0], pd.array([0, 1, 1], dtype="Int64")], ids=["bool", "mean", "Int64"]
)
def test_a_flag_may_be_a_boolean_a_mean_or_nullable(flag):
    """A flag resampled with the frame is a mean of 0s and 1s: part of the hour was filled."""
    out = without_filled(frame_of([1.0, 1.0, 1.0], flag), "price")
    assert out["price"].notna().tolist() == [True, False, False]
    assert out["price_imputed"].astype(float).tolist() == [0.0, 0.0, 0.0]
