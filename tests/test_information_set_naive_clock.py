"""A naive index is read on the issue zone's clock, so one that is on another market's clock is refused.

`DSTNormalizeTransformer` leaves a naive index. Made from a Lisbon frame and judged with an issue in Brussels (the default zone),
it was read an hour early: `load_forecast_d+2` of period 0 passed an 11:45 issue and `price_d+1` of period 23, which Brussels
delivers on the day after, a 13:30 one. The zone comes from the transformers told to the information set, else from its
sources' markets, and from the frame itself in a model's run. Markets on Brussels' clock (DE_LU, PL) are read as before."""

import copy
import datetime
import pickle

import dateutil.tz
import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources import (
    CalendarSource,
    CsvSource,
    EcmwfForecastSource,
    EnergyChartsSource,
    EntsoeSource,
    EpftoolboxBenchmarkSource,
    FuelSource,
    OpenMeteoSource,
)
from epftoolbox2.data.transformers import (
    DailyProfileTransformer,
    DailyStatsTransformer,
    DSTNormalizeTransformer,
    ImputeTransformer,
    LagTransformer,
    LambdaTransformer,
    PeriodStatsTransformer,
    ResampleTransformer,
    RollingStatsTransformer,
    TimezoneTransformer,
)
from epftoolbox2.data.transformers.base import Transformer
from epftoolbox2.data.transformers.dst_normalize import WALL_CLOCK_ATTR
from epftoolbox2.information_set import (
    Availability,
    InformationSet,
    InformationSetError,
    perturb_recent,
    perturb_unknown,
)
from epftoolbox2.models import NaiveModel, OLSModel
from epftoolbox2.pipelines import DataPipeline, ModelPipeline, Workflow

BRUSSELS = "Europe/Brussels"
LISBON = "Europe/Lisbon"
NAMES = ["load_forecast_d+1", "load_forecast_d+2", "price", "price_d+1", "load_actual_h-2"]
REFUSED = r"naive index.*issue zone 'Europe/Brussels'(.|\n)*'Europe/Lisbon'"


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.setenv("MAX_PROCESSES", "1")
    monkeypatch.setenv("THREADS_PER_PROCESS", "1")


def _source(area, **kwargs):
    return EntsoeSource(area, api_key="offline-not-used", type=["load", "price"], **kwargs)


def _hourly(zone, start="2024-01-01", end="2024-12-31"):
    hours = pd.date_range(start, end, freq="1h", tz=zone, inclusive="left")
    rng = np.random.default_rng(0)
    columns = ("load_forecast", "price", "load_actual")
    return pd.DataFrame({name: rng.standard_normal(len(hours)) for name in columns}, index=hours)


def _lagged(frame):
    frame = LagTransformer(columns=["load_forecast", "price"], lags=[-1, -2], freq="day").transform(frame)
    return LagTransformer(columns=["load_actual"], lags=[2], freq="1h").transform(frame)


def _for_a_model(zone):
    """A naive frame a model can run on: without the target's own forward shifts."""
    frame = DSTNormalizeTransformer(freq="1h").transform(_hourly(zone))
    return LagTransformer(columns=["load_forecast"], lags=[-1], freq="day").transform(frame)


def _late(info, index, start="2024-02-05", end="2024-12-20"):
    """The late (predictor, period) cells over both 2024 switches."""
    found, _ = info.violations(
        {(period, 1): NAMES for period in range(24)}, "price", "1h", index, start, end, check_target=False
    )
    return {(one.predictor, one.period) for one in found}


# ---------------------------------------------------------------------------
# The frame on another clock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "issue, name, period",
    [("11:45", "load_forecast_d+2", 0), ("13:30", "price_d+1", 23), ("11:45", "load_actual_h-2", 11)],
)
def test_a_lisbon_frame_made_naive_is_refused_for_an_issue_in_brussels(issue, name, period):
    """Each cell is late on the Lisbon index and was accepted on the naive one."""
    aware = _hourly(LISBON)
    naive = DSTNormalizeTransformer(freq="1h").transform(aware)
    info = InformationSet(issue).with_source_rules([_source("PT")])
    assert (name, period) in _late(info, _lagged(aware).index)
    with pytest.raises(InformationSetError, match=REFUSED):
        _late(info, _lagged(naive).index)


def test_every_way_of_reading_the_index_refuses_it():
    """`check`, the listing of "warn", the newest published targets, a predictor function's `ctx`, `explain` and `verify`'s probes."""
    frame = _for_a_model(LISBON)
    frame.attrs = {}  # so that only what the information set was told can say it
    info = InformationSet("11:45").with_source_rules([_source("PT")])
    lists = {(0, 1): ["price"]}
    span = ("2024-06-01", "2024-06-02")
    for read in (info.check, info.late_uses):
        with pytest.raises(InformationSetError, match=REFUSED):
            read(lists, "price", "1h", frame.index, *span)
    with pytest.raises(InformationSetError, match=REFUSED):
        info.newest_targets("price", "1h", frame.index, pd.DatetimeIndex(["2024-06-01"]), horizon=1)

    def ctx_list(ctx):
        return ["price"] if ctx.published("price") else ["load_forecast_d+1"]

    for predictors in (["price"], ctx_list):
        pipeline = ModelPipeline(information_set=info, availability="warn").add_model(
            OLSModel(predictors, training_window=30, name="m")
        )
        with pytest.raises(InformationSetError, match=REFUSED):
            pipeline.run(data=frame, test_start=span[0], test_end=span[1], horizon=1)
        with pytest.raises(InformationSetError, match=REFUSED):
            pipeline.verify(frame, *span, horizon=1, days=1)
        with pytest.raises(InformationSetError, match=REFUSED):
            pipeline.explain(frame, "m", horizon=1, hour=0, test=span, echo=False)


def test_a_model_s_run_refuses_a_frame_that_names_its_clock_whatever_the_information_set_knows():
    """An `issue_time=` alone, told no source: the frame's own record (`df.attrs`) says which clock its index is on."""
    frame = _for_a_model(LISBON)
    assert frame.attrs[WALL_CLOCK_ATTR] == LISBON
    run = dict(test_start="2024-06-01", test_end="2024-06-02", horizon=1)
    model = OLSModel(["load_forecast_d+1"], training_window=30, name="m")
    for level in ("raise", "warn"):
        with pytest.raises(InformationSetError, match=REFUSED):
            ModelPipeline(issue_time="11:45", availability=level).add_model(model).run(data=frame, **run)
    with pytest.raises(InformationSetError, match=REFUSED):
        ModelPipeline(issue_time="11:45", availability="none").add_model(
            OLSModel(["load_forecast_d+1"], training_window=30, newest_target="published", name="p")
        ).run(data=frame, **run)
    ModelPipeline(issue_time="11:45", availability="none").add_model(model).run(
        data=frame, **run
    )  # nothing reads the rules
    here = ModelPipeline(issue_time="10:45", issue_timezone=LISBON, availability="warn").add_model(model)
    assert here.run(data=frame, **run).forecast_counts()["produced"].tolist() == [48]


def test_at_level_none_a_frame_is_refused_where_the_rules_still_decide():
    """A predictor function's `ctx` and a `known_only` model answer from the rules at every level."""
    frame = _for_a_model(LISBON)
    run = dict(test_start="2024-06-01", test_end="2024-06-02", horizon=1)

    def asks(ctx):
        return ["load_forecast_d+1"] if ctx.published("load_forecast_d+1") else ["load_actual"]

    for model in (OLSModel(asks, training_window=30, name="m"), NaiveModel(["load_forecast_d+1"], name="m")):
        with pytest.raises(InformationSetError, match=REFUSED):
            ModelPipeline(issue_time="11:45", availability="none").add_model(model).run(data=frame, **run)


def test_explain_and_the_probes_read_the_frame_s_mark():
    frame = _for_a_model(LISBON)
    model = OLSModel(["load_forecast_d+1"], training_window=30, name="m")
    pipeline = ModelPipeline(issue_time="11:45").add_model(model)
    with pytest.raises(InformationSetError, match=REFUSED):
        pipeline.explain(frame, "m", horizon=1, hour=23, echo=False)
    for probe in (perturb_unknown, perturb_recent):
        with pytest.raises(InformationSetError, match=REFUSED):
            probe(frame, "2024-06-01", InformationSet("11:45"), "1h", ["load_forecast_d+1"])


class _Rebuilt(Transformer):
    """A user's transformer that returns a new frame, as `pd.DataFrame(...)` makes it."""

    def transform(self, df):
        return pd.DataFrame({name: df[name].to_numpy() for name in df.columns}, index=df.index)


@pytest.mark.parametrize(
    "transformer",
    [
        LagTransformer(columns=["price"], lags=[1], freq="day"),
        DailyProfileTransformer(columns=["price"]),
        DailyStatsTransformer(columns=["price"]),
        PeriodStatsTransformer(columns=["price"], freq="30min"),
        RollingStatsTransformer(column="price", window_days=2),
        ResampleTransformer(freq="1h"),
        ImputeTransformer(columns=["price"]),
        LambdaTransformer(columns={"twice": "price * 2"}),
        _Rebuilt(),
    ],
    ids=lambda one: type(one).__name__,
)
def test_the_frame_s_mark_stays_through_every_later_transformer(transformer, monkeypatch):
    """`pd.concat` and a new frame drop `attrs`: the documented chain normalises, then takes profiles, and lost the zone."""
    hourly = _hourly(LISBON, end="2024-01-20")
    freq = getattr(transformer, "freq", None)
    if isinstance(transformer, PeriodStatsTransformer):
        hourly = hourly.resample("30min").ffill()
    naive = DSTNormalizeTransformer(freq=freq if freq == "30min" else "1h").transform(hourly)
    pipeline = DataPipeline(sources=[], transformers=[transformer], timezone=LISBON)
    assert pipeline._run_transformers(naive).attrs[WALL_CLOCK_ATTR] == LISBON
    if not isinstance(transformer, _Rebuilt):
        assert transformer.transform(naive).attrs[WALL_CLOCK_ATTR] == LISBON


def _csv(path, zone):
    _hourly(zone, end="2024-07-01").tz_convert("UTC").rename_axis("datetime").to_csv(path)
    return str(path)


@pytest.mark.parametrize("zone, refused", [(LISBON, True), ("Europe/Warsaw", False)])
def test_a_workflow_tells_its_transformers(tmp_path, zone, refused):
    """The zone of the pipeline, its TimezoneTransformer's and so its normaliser's; no source here has a market."""
    data = DataPipeline(
        sources=[CsvSource(_csv(tmp_path / "data.csv", zone))],
        transformers=[
            TimezoneTransformer(),
            DSTNormalizeTransformer(freq="1h"),
            LagTransformer(columns=["load_forecast"], lags=[-1], freq="day"),
        ],
        timezone=zone,
    )
    data.save(tmp_path / "data.yaml")
    model = OLSModel(["load_forecast_d+1"], training_window=30, name="m")
    ModelPipeline(issue_time="11:45", availability="warn").add_model(model).save(tmp_path / "model.yaml")
    workflow = Workflow(
        "2024-01-01",
        "2024-07-01",
        "2024-06-01",
        "2024-06-02",
        data_pipeline=tmp_path / "data.yaml",
        model_pipeline=tmp_path / "model.yaml",
        model_horizon=1,
    )
    if refused:
        with pytest.raises(InformationSetError, match=REFUSED):
            workflow.run()
    else:
        assert workflow.run().forecast_counts()["produced"].tolist() == [48]


def test_the_message_says_both_ways_out():
    index = DSTNormalizeTransformer(freq="1h").transform(_hourly(LISBON)).index
    with pytest.raises(InformationSetError) as caught:
        _late(InformationSet("11:45").with_source_rules([_source("PT")]), index)
    message = str(caught.value)
    for part in (
        "EntsoeSource('PT') is a source for 'Europe/Lisbon'",
        "-60 minutes",
        "DSTNormalizeTransformer(tz='Europe/Brussels')",
        "issue_timezone='Europe/Lisbon'",
        "11:45 Europe/Brussels is 10:45 there",
        "with_source_rules([*data_pipeline.sources, *data_pipeline.transformers])",
    ):
        assert part in message


# ---------------------------------------------------------------------------
# What says which clock the frame is on
# ---------------------------------------------------------------------------


def test_the_transformers_outweigh_the_source_s_market():
    """A Portuguese frame normalised in Brussels' zone is on the issue clock: told the transformers it passes, with the verdicts of
    the same frame before it was normalised; told the source alone it can't be known, and the message asks for them."""
    in_brussels = _hourly(LISBON).tz_convert(BRUSSELS)
    normaliser = DSTNormalizeTransformer(freq="1h")
    naive = _lagged(normaliser.transform(in_brussels))
    info = InformationSet("11:45")
    source = info.with_source_rules([_source("PT")])
    assert _late(source.with_source_rules([normaliser]), naive.index) == _late(source, _lagged(in_brussels).index)
    with pytest.raises(InformationSetError, match="pass the transformers"):
        _late(source, naive.index)


@pytest.mark.parametrize(
    "told",
    [
        lambda: [DSTNormalizeTransformer(tz=LISBON)],
        lambda: [TimezoneTransformer(LISBON), DSTNormalizeTransformer()],
        lambda: [TimezoneTransformer(LISBON)],
        lambda: [_source("DE_LU"), TimezoneTransformer(LISBON), DSTNormalizeTransformer()],
        lambda: [_source("ES"), _source("PT")],
        lambda: [OpenMeteoSource(latitude=38.7, longitude=-9.1, columns=["temperature_2m"], timezone=LISBON)],
        lambda: [CalendarSource("PT", timezone=LISBON)],
        lambda: [EcmwfForecastSource(latitude=38.7, longitude=-9.1, timezone=LISBON)],
        lambda: [FuelSource("the_gas", timezone=LISBON)],
        lambda: DataPipeline(sources=[_source("ES")], timezone=LISBON).sources,
        lambda: [EnergyChartsSource("pt", type=["power"])],
        lambda: [EnergyChartsSource(bzn="PT", type=["price"], allow_restricted_prices=True)],
        lambda: DataPipeline(sources=[EnergyChartsSource("de", type=["power"])], timezone=LISBON).sources,
    ],
    ids=[
        "tz",
        "chain",
        "zone alone",
        "transformers first",
        "neighbours",
        "weather",
        "calendar",
        "ecmwf",
        "fuel",
        "bound",
        "energy-charts",
        "energy-charts price",
        "energy-charts bound",
    ],
)
def test_transformers_and_sources_that_put_a_frame_in_lisbon(told):
    index = pd.date_range("2024-01-01", "2024-12-31", freq="1h")
    info = InformationSet("11:45").with_source_rules(told())
    with pytest.raises(InformationSetError, match=REFUSED):
        _late(info, index)


@pytest.mark.parametrize(
    "country, kwargs, zone",
    [
        ("de", {}, BRUSSELS),
        ("ie", {"type": ["power"]}, "Europe/Dublin"),
        ("uk", {"type": ["power"]}, "Europe/London"),
        ("ua", {"bzn": "UA-IPS", "type": ["price"]}, "Europe/Kiev"),
        ("de", {"bzn": "FI", "type": ["price"]}, "Europe/Helsinki"),
        ("de", {"bzn": "FI", "type": ["price", "power"]}, None),  # two markets on two clocks: neither is the frame's
        ("eu", {"type": ["power"]}, None),
    ],
)
def test_the_market_of_an_energy_charts_source(country, kwargs, zone):
    assert EnergyChartsSource(country, allow_restricted_prices=True, **kwargs).market_timezone == zone


def test_two_pipelines_in_two_zones_can_share_an_energy_charts_source():
    source = EnergyChartsSource("de", type=["power"])
    for zone in (BRUSSELS, LISBON):
        DataPipeline(sources=[source], timezone=zone)
        assert source.market_timezone == zone


@pytest.mark.parametrize("area", ["PT", "FI"])
def test_the_frame_s_mark_outweighs_the_source_s_market(area):
    """A Portuguese or Finnish source on a frame that says it was normalised in Brussels' zone: the source knows its market alone, and
    the run was refused. A mark on another clock is refused still, and so is one the transformers told contradict."""
    frame = _for_a_model(BRUSSELS)
    info = InformationSet("11:45").with_source_rules([_source(area)])
    model = OLSModel(["load_forecast_d+1"], training_window=30, name="m")
    run = dict(test_start="2024-06-01", test_end="2024-06-02", horizon=1)

    def produced(info, data):
        pipeline = ModelPipeline(information_set=info, availability="warn").add_model(model)
        return pipeline.run(data=data, **run).forecast_counts()["produced"].tolist()

    assert produced(info, frame) == [48]
    unmarked = frame.copy()
    unmarked.attrs = {}
    with pytest.raises(InformationSetError, match="pass the transformers"):
        produced(info, unmarked)
    with pytest.raises(InformationSetError, match=REFUSED):
        produced(info, _for_a_model(LISBON))
    with pytest.raises(InformationSetError, match=REFUSED):
        produced(info.with_source_rules([DSTNormalizeTransformer(tz=LISBON)]), frame)


@pytest.mark.parametrize(
    "zone",
    [
        dateutil.tz.tzoffset(None, 3600),
        dateutil.tz.tzoffset("X", 3600),
        datetime.timezone(datetime.timedelta(hours=1)),
        datetime.timezone(datetime.timedelta(hours=1), "X"),
    ],
    ids=["dateutil", "dateutil named", "datetime", "datetime named"],
)
def test_a_frame_normalised_on_a_fixed_offset_is_marked_whatever_object_names_it(zone):
    """UTC+1 is an hour behind Brussels in summer. Only an unnamed `datetime.timezone` was marked; the others passed unseen."""
    _refused_on_utc_plus_1(zone)


def test_a_frame_normalised_on_a_pytz_offset_is_marked():
    _refused_on_utc_plus_1(pytest.importorskip("pytz").FixedOffset(60))


def _refused_on_utc_plus_1(zone):
    hourly = _hourly(BRUSSELS)
    frame = DSTNormalizeTransformer(freq="1h").transform(hourly.set_axis(hourly.index.tz_convert(zone)))
    frame = LagTransformer(columns=["load_forecast"], lags=[-1], freq="day").transform(frame)
    assert frame.attrs[WALL_CLOCK_ATTR] == "UTC+01:00"
    pipeline = ModelPipeline(issue_time="11:45").add_model(
        OLSModel(["load_forecast_d+1"], training_window=30, name="m")
    )
    with pytest.raises(InformationSetError, match="UTC\\+01:00"):
        pipeline.run(data=frame, test_start="2024-06-01", test_end="2024-06-02", horizon=1)


def test_a_zone_bound_after_the_information_set_was_told_counts():
    """A `DataPipeline(timezone=...)` binds its sources' zone, which can be after they were told; it is read when a frame is judged."""
    source = _source("ES")
    info = InformationSet("11:45").with_source_rules([source])
    index = pd.date_range("2024-01-01", "2024-12-31", freq="1h")
    _late(info, index)  # Madrid is on Brussels' clock
    DataPipeline(sources=[source], timezone=LISBON)
    with pytest.raises(InformationSetError, match=REFUSED):
        _late(info, index)


def test_an_information_set_told_a_source_copies_and_pickles():
    """A source holds a session or a lock that neither `copy.deepcopy` nor `pickle` takes, and `explain` and `verify` copy a model
    that keeps the information set. A copy answers as the original; a pickle with the zones known by then."""
    told = [_source("PT"), OpenMeteoSource(latitude=38.7, longitude=-9.1, columns=["temperature_2m"], timezone=LISBON)]
    index = pd.date_range("2024-01-01", "2024-12-31", freq="1h")
    for source in told:
        info = InformationSet("11:45").with_source_rules([source])
        for one in (copy.deepcopy(info), pickle.loads(pickle.dumps(info)), pickle.loads(pickle.dumps(info)).copy()):
            with pytest.raises(InformationSetError, match=REFUSED):
                _late(one, index)
        assert _late(pickle.loads(pickle.dumps(info)), _hourly(LISBON).index) == _late(info, _hourly(LISBON).index)


def test_explain_and_verify_after_a_foundation_model_ran():
    """The model keeps the information set its series were cut by, and both copy the model."""
    from tests.models.test_foundation import FakeFM

    frame = _hourly("Europe/Warsaw")
    info = InformationSet("11:45").with_source_rules([_source("PL")])
    pipeline = ModelPipeline(information_set=info).add_model(FakeFM(known_ahead=(), context=3, name="fm"))
    run = dict(horizon=1, freq="1h")
    pipeline.run(data=frame, test_start="2024-06-01", test_end="2024-06-02", **run)
    assert pipeline.explain(frame, "fm", hour=0, test=("2024-06-01", "2024-06-02"), echo=False, **run)
    assert len(pipeline.verify(frame, "2024-06-01", "2024-06-02", days=1, **run).table()) == 1


def test_a_told_normaliser_that_ran_says_its_zone_and_a_copy_keeps_it():
    normaliser = DSTNormalizeTransformer(freq="1h")
    info = InformationSet("11:45").with_source_rules([normaliser])
    index = pd.date_range("2024-01-01", "2024-12-31", freq="1h")
    _late(info, index)  # nothing says a zone yet
    normaliser.transform(_hourly(LISBON, end="2024-01-05"))
    for one in (info, info.copy(), info.with_source_rules([])):
        with pytest.raises(InformationSetError, match=REFUSED):
            _late(one, index)


# ---------------------------------------------------------------------------
# The ordinary path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("area, zone", [("DE_LU", "Europe/Berlin"), ("PL", "Europe/Warsaw"), ("FR", "Europe/Paris")])
@pytest.mark.parametrize("issue", ["11:45", "13:30"])
def test_markets_on_brussels_clock_are_read_as_they_were(area, zone, issue):
    """The verdicts of the naive frame, told source, transformers or both, are those told nothing, on both switches of the year."""
    normaliser = DSTNormalizeTransformer(freq="1h")
    index = _lagged(normaliser.transform(_hourly(zone))).index
    info = InformationSet(issue)
    plain = _late(info, index)
    assert plain == _late(info, _lagged(_hourly(zone)).index)
    transformers = [TimezoneTransformer(zone), normaliser]
    for told in ([_source(area)], transformers, [_source(area), CalendarSource(area[:2]), *transformers]):
        assert _late(info.with_source_rules(told), index) == plain


def test_an_index_with_a_zone_is_judged_in_it_whatever_was_told():
    aware = _lagged(_hourly(LISBON))
    info = InformationSet("11:45")
    told = info.with_source_rules([TimezoneTransformer("Europe/Helsinki"), _source("PT")])
    assert _late(told, aware.index) == _late(info.with_source_rules([_source("PT")]), aware.index)


def test_zones_are_compared_by_their_clocks_over_the_frame():
    """Not by name (Dublin is Lisbon's clock), and only over the frame's days: Turkey was on Helsinki's clock until its summer of
    2016 never ended."""
    index = pd.date_range("2024-01-01", "2024-12-31", freq="1h")
    _late(InformationSet("10:45", "Europe/Dublin").with_source_rules([_source("PT")]), index)
    told = InformationSet("11:45", "Europe/Istanbul").with_source_rules([TimezoneTransformer("Europe/Helsinki")])
    early = pd.date_range("2014-05-01", "2014-10-01", freq="1h")
    _late(told, early, "2014-06-01", "2014-06-05")
    with pytest.raises(InformationSetError, match="Europe/Helsinki"):
        _late(told, pd.date_range("2016-10-01", "2016-12-31", freq="1h"), "2016-12-01", "2016-12-05")


@pytest.mark.parametrize("dataset, issue_zone", [("DE", BRUSSELS), ("NP", BRUSSELS), ("PJM", "Etc/GMT+5")])
def test_benchmark_files_are_their_market_s_wall_clock(dataset, issue_zone):
    """`Etc/GMT-1` only labels the files' local time, as the LEAR example and docs read it, with the source told alone or with
    its pipeline's transformers."""
    source = EpftoolboxBenchmarkSource(dataset)
    zone = source.index_timezone
    normaliser = DSTNormalizeTransformer(freq="1h")
    frame = normaliser.transform(_hourly(zone))
    rules = {"price": Availability.published("13:00", 1, timezone=zone)}
    info = InformationSet("11:45", issue_zone, rules=rules)
    calendar = CalendarSource("DE", timezone=zone)
    by_source = _late(info.with_source_rules([source]), frame.index)
    for told in ([source, calendar], [source, calendar, TimezoneTransformer(zone), normaliser]):
        assert _late(info.with_source_rules(told), frame.index) == by_source
    info.with_source_rules([source]).check_naive_frame(frame)
    info.check_naive_frame(frame)


def test_the_american_benchmark_on_brussels_clock_is_refused():
    """Told its source, or by the frame alone: neither reading of its label is Brussels' clock."""
    source = EpftoolboxBenchmarkSource("PJM")
    index = pd.date_range("2016-01-01", "2016-12-31", freq="1h")
    info = InformationSet("11:45")
    with pytest.raises(InformationSetError, match="America/New_York"):
        _late(info.with_source_rules([source]), index, "2016-06-01", "2016-06-05")
    frame = DSTNormalizeTransformer(freq="1h").transform(_hourly(source.index_timezone))
    with pytest.raises(InformationSetError, match="America/New_York"):
        info.check_naive_frame(frame)
    InformationSet("11:45", "America/New_York").check_naive_frame(frame)


def test_a_fixed_offset_is_not_told_to_convert():
    """A copy of a benchmark file is refused as a CSV (nothing says its zone is a label), without the advice to convert it, which
    would move its summer hours."""
    index = pd.date_range("2024-01-01", "2024-12-31", freq="1h")
    told = InformationSet("11:45").with_source_rules([TimezoneTransformer("Etc/GMT-1"), DSTNormalizeTransformer()])
    with pytest.raises(InformationSetError, match=r"Issue on the data's clock: issue_timezone='Etc/GMT-1'") as caught:
        _late(told, index)
    assert "Normalise the data" not in str(caught.value)


def test_the_frame_s_mark_survives_a_parquet_file(tmp_path):
    frame = DSTNormalizeTransformer(freq="1h").transform(_hourly(LISBON, end="2024-01-05"))
    assert frame.attrs == {WALL_CLOCK_ATTR: LISBON}
    frame.to_parquet(tmp_path / "frame.parquet")
    with pytest.raises(InformationSetError, match=REFUSED):
        InformationSet("11:45").check_naive_frame(pd.read_parquet(tmp_path / "frame.parquet"))
