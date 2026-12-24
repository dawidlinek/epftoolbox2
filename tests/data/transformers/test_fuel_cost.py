"""FuelCostTransformer: unit conversions, the switch price, NaN, configuration errors, YAML, and the information set.

Nothing here touches the network: the FuelSource tests use a fake provider put into the catalogue (the fixture is a
copy of the one in tests/data/sources/test_fuel.py)."""

import re
import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel.spec import FuelSeries, Provider, Release
from epftoolbox2.data.sources.fuel import FuelSource
from epftoolbox2.data.transformers import FuelCostTransformer
from epftoolbox2.data.transformers.fuel_cost import MWH_PER_MMBTU
from epftoolbox2.information_set import Availability, InformationSet, InformationSetError
from epftoolbox2.pipelines import DataPipeline
from epftoolbox2.results.vintages import vintage_rows

WARSAW = "Europe/Warsaw"
BRUSSELS = "Europe/Brussels"


def frame(**columns):
    index = pd.date_range("2024-03-01", periods=len(next(iter(columns.values()))), freq="h", tz=WARSAW)
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in columns.items()}, index=index)


# -- formulas -----------------------------------------------------------------------------------------------------


def test_gas_in_eur_per_mwh_with_carbon():
    df = frame(gas=[30.0], co2=[80.0])
    out = FuelCostTransformer(gas="gas", carbon="co2").transform(df)
    assert out["fuel_gas_fuel_cost"].iloc[0] == pytest.approx(60.0)  # 30 / 0.50
    assert out["fuel_gas_cost"].iloc[0] == pytest.approx(92.32)  # (30 + 80 * 0.202) / 0.50
    assert {"fuel_coal_cost", "fuel_coal_fuel_cost", "fuel_switch_price"}.isdisjoint(out.columns)


def test_gas_in_usd_per_mmbtu_is_converted_with_the_dollar_rate():
    df = frame(gas=[10.0], usd=[1.25])
    out = FuelCostTransformer(gas="gas", gas_unit="USD/MMBtu", usd_rate="usd", gas_efficiency=1.0).transform(df)
    # 10 USD/MMBtu / 0.29307107 MWh/MMBtu = 34.1214 USD/MWh; / 1.25 USD per EUR = 27.2971 EUR/MWh
    assert out["fuel_gas_fuel_cost"].iloc[0] == pytest.approx(27.297133081)
    assert MWH_PER_MMBTU == 0.29307107
    assert "fuel_gas_cost" not in out.columns  # no carbon column: the full cost is not emitted


def test_coal_in_usd_per_tonne_with_carbon():
    df = frame(coal=[120.0], usd=[1.2], co2=[80.0])
    out = FuelCostTransformer(coal="coal", usd_rate="usd", carbon="co2").transform(df)
    # 120 USD/t / 1.2 = 100 EUR/t; / 6.978 MWh/t = 14.3308 EUR/MWh_th; / 0.38 = 37.7125 EUR/MWh_el
    assert out["fuel_coal_fuel_cost"].iloc[0] == pytest.approx(37.712509994)
    # (14.3308 + 80 * 0.341) / 0.38
    assert out["fuel_coal_cost"].iloc[0] == pytest.approx(109.501983678)


def test_coal_in_eur_per_tonne_needs_no_dollar_rate():
    out = FuelCostTransformer(coal="coal", coal_unit="EUR/t", coal_energy=7.0, coal_efficiency=0.4).transform(
        frame(coal=[56.0])
    )
    assert out["fuel_coal_fuel_cost"].iloc[0] == pytest.approx(20.0)  # 56 / 7 / 0.4


def test_switch_price_by_hand_and_needs_no_carbon_column():
    out = FuelCostTransformer(gas="gas", coal="coal", usd_rate="usd").transform(
        frame(gas=[30.0], coal=[120.0], usd=[1.2])
    )
    # (60 - 37.7125) / (0.341 / 0.38 - 0.202 / 0.50)
    assert out["fuel_switch_price"].iloc[0] == pytest.approx(45.174131653)


def test_switch_price_makes_the_two_costs_equal():
    rng = np.random.default_rng(3)
    n = 50
    df = frame(gas=rng.uniform(5, 150, n), coal=rng.uniform(50, 400, n), usd=rng.uniform(0.9, 1.4, n))
    transformer = FuelCostTransformer(
        gas="gas",
        coal="coal",
        usd_rate="usd",
        gas_efficiency=0.55,
        coal_efficiency=0.36,
        gas_emission_factor=0.19,
        coal_emission_factor=0.35,
    )
    out = transformer.transform(df)
    with_carbon = FuelCostTransformer(**{**_params(transformer), "carbon": "co2"}).transform(
        out.drop(columns=transformer.output_columns()).assign(co2=out["fuel_switch_price"])
    )
    np.testing.assert_allclose(with_carbon["fuel_gas_cost"], with_carbon["fuel_coal_cost"], rtol=1e-10)
    # above the switch price gas is the cheaper plant
    above = FuelCostTransformer(**{**_params(transformer), "carbon": "co2"}).transform(
        out.drop(columns=transformer.output_columns()).assign(co2=out["fuel_switch_price"] + 1.0)
    )
    assert (above["fuel_gas_cost"] < above["fuel_coal_cost"]).all()


def test_switch_price_is_nan_when_the_emission_terms_are_equal():
    out = FuelCostTransformer(
        gas="gas",
        coal="coal",
        coal_unit="EUR/t",
        gas_efficiency=0.5,
        coal_efficiency=0.5,
        gas_emission_factor=0.3,
        coal_emission_factor=0.3,
    ).transform(frame(gas=[30.0, 40.0], coal=[100.0, 90.0]))
    assert out["fuel_switch_price"].isna().all()


def test_nan_in_any_input_gives_nan_on_that_row_only():
    df = frame(
        gas=[30.0, np.nan, 30.0, 30.0],
        coal=[120.0, 120.0, np.nan, 120.0],
        usd=[1.2, 1.2, 1.2, np.nan],
        co2=[np.nan, 80.0, 80.0, 80.0],
    )
    out = FuelCostTransformer(gas="gas", coal="coal", carbon="co2", usd_rate="usd").transform(df)
    assert out["fuel_gas_fuel_cost"].isna().tolist() == [False, True, False, False]
    assert out["fuel_gas_cost"].isna().tolist() == [True, True, False, False]
    assert out["fuel_coal_fuel_cost"].isna().tolist() == [False, False, True, True]
    assert out["fuel_coal_cost"].isna().tolist() == [True, False, True, True]
    assert out["fuel_switch_price"].isna().tolist() == [False, True, True, True]


def test_rows_and_inputs_are_kept_and_nothing_is_shifted():
    df = frame(gas=[10.0, 20.0, 30.0], co2=[1.0, 2.0, 3.0])
    out = FuelCostTransformer(gas="gas", carbon="co2", prefix="").transform(df)
    assert out.index.equals(df.index)
    pd.testing.assert_frame_equal(out[["gas", "co2"]], df)
    assert out["gas_fuel_cost"].tolist() == pytest.approx([20.0, 40.0, 60.0])


# -- configuration ------------------------------------------------------------------------------------------------


def test_missing_column_is_named():
    with pytest.raises(ValueError, match=r"\['co2'\] not in the data"):
        FuelCostTransformer(gas="gas", carbon="co2").transform(frame(gas=[30.0]))


def test_existing_output_column_is_not_overwritten():
    with pytest.raises(ValueError, match="fuel_gas_fuel_cost"):
        FuelCostTransformer(gas="gas").transform(frame(gas=[30.0], fuel_gas_fuel_cost=[1.0]))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "give `gas`, `coal`"),
        ({"carbon": "co2"}, "give `gas`, `coal`"),
        ({"gas": "g", "gas_unit": "EUR/MWh_el"}, "gas_unit"),
        ({"coal": "c", "coal_unit": "USD/MWh"}, "coal_unit"),
        ({"coal": "c"}, "needs `usd_rate`"),
        ({"gas": "g", "gas_unit": "USD/MMBtu"}, "needs `usd_rate`"),
        ({"gas": "g", "usd_rate": "usd"}, "no configured price is in USD"),
        ({"gas": "g", "gas_efficiency": 0}, "gas_efficiency"),
        ({"gas": "g", "gas_efficiency": 55}, "gas_efficiency"),
        ({"gas": "g", "gas_emission_factor": -0.1}, "gas_emission_factor"),
        ({"coal": "c", "coal_unit": "EUR/t", "coal_energy": 0}, "coal_energy"),
        ({"gas": "g", "gas_efficiency": "0.5"}, "must be a number"),
    ],
)
def test_bad_configuration_is_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        FuelCostTransformer(**kwargs)


def test_derived_columns_name_the_inputs_of_each_output():
    transformer = FuelCostTransformer(
        gas="fuel_wb_gas_eu", gas_unit="USD/MMBtu", coal="fuel_api2_front", carbon="fuel_eua", usd_rate="fuel_ecb_usd"
    )
    assert transformer.derived_columns() == {
        "fuel_gas_fuel_cost": ["fuel_wb_gas_eu", "fuel_ecb_usd"],
        "fuel_gas_cost": ["fuel_wb_gas_eu", "fuel_ecb_usd", "fuel_eua"],
        "fuel_coal_fuel_cost": ["fuel_api2_front", "fuel_ecb_usd"],
        "fuel_coal_cost": ["fuel_api2_front", "fuel_ecb_usd", "fuel_eua"],
        "fuel_switch_price": ["fuel_wb_gas_eu", "fuel_ecb_usd", "fuel_api2_front"],
    }


def _params(transformer):
    names = [
        "gas",
        "gas_unit",
        "coal",
        "coal_unit",
        "carbon",
        "usd_rate",
        "gas_efficiency",
        "coal_efficiency",
        "gas_emission_factor",
        "coal_emission_factor",
        "coal_energy",
        "prefix",
    ]
    return {name: getattr(transformer, name) for name in names}


def test_yaml_round_trip(tmp_path):
    original = FuelCostTransformer(
        gas="fuel_wb_gas_eu",
        gas_unit="USD/MMBtu",
        coal="fuel_api2_front",
        coal_unit="USD/t",
        carbon="fuel_eua_auction",
        usd_rate="fuel_ecb_usd",
        gas_efficiency=0.55,
        coal_efficiency=0.4,
        gas_emission_factor=0.182,
        coal_emission_factor=0.35,
        coal_energy=7.0,
        prefix="mc",
    )
    path = tmp_path / "dp.yaml"
    DataPipeline(transformers=[original]).save(path)
    loaded = DataPipeline.load(path).transformers[0]
    assert isinstance(loaded, FuelCostTransformer)
    assert _params(loaded) == _params(original)


# -- the information set ------------------------------------------------------------------------------------------


class FakeProvider(Provider):
    name = "fake"
    attribution = "Fake data"

    def __init__(self, data):
        self.data = data
        self.calls = []

    def fetch(self, http, series, since, until):
        self.calls.append((tuple(s.id for s in series), since, until))
        return {s.id: self.data[s.id] for s in series}


GAS = FuelSeries(
    id="fake_gas",
    provider="fake",
    key="g",
    unit="EUR/MWh",
    period="day",
    release=Release("after_day", days_after=1, time="00:00", zone=BRUSSELS),
    max_age=5,
    vintage="snapshot",
    description="fake gas price",
)
CARBON = FuelSeries(
    id="fake_carbon",
    provider="fake",
    key="c",
    unit="EUR/t",
    period="day",
    release=Release("after_day", days_after=1, time="00:00", zone=BRUSSELS),
    max_age=5,
    vintage="latest_revision",
    description="fake carbon price",
)


@pytest.fixture
def fake(monkeypatch):
    days = [d for d in pd.date_range("2024-02-01", "2024-04-30", freq="D") if d.weekday() < 5]
    data = {
        "fake_gas": pd.Series({d: 20.0 + d.day for d in days}),
        "fake_carbon": pd.Series({d: 60.0 + d.day for d in days}),
    }
    provider = FakeProvider(data)
    monkeypatch.setitem(_fuel.CATALOGUE, "fake_gas", GAS)
    monkeypatch.setitem(_fuel.CATALOGUE, "fake_carbon", CARBON)
    monkeypatch.setitem(_fuel.PROVIDERS, "fake", provider)
    return provider


HOURLY_WARSAW = pd.date_range("2024-03-01", periods=24 * 30, freq="h", tz=WARSAW)
OUTPUTS = ["fuel_gas_fuel_cost", "fuel_gas_cost", "fuel_gas_cost_d-1"]


def _check(info, predictors, index=HOURLY_WARSAW):
    expanded = {(p, 1): list(predictors) for p in range(24)}
    info.check(expanded, "price", "1h", index, "2024-03-10", "2024-03-12", check_target=False)


def test_pipeline_output_feeds_the_transformer(fake, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = FuelSource(["fake_gas", "fake_carbon"], issue_time="11:45", age=False)
    transformer = FuelCostTransformer(gas="fuel_fake_gas", carbon="fuel_fake_carbon")
    df = DataPipeline(sources=[source], transformers=[transformer], timezone=WARSAW).run("2024-03-04", "2024-03-06")
    expected = (df["fuel_fake_gas"] + df["fuel_fake_carbon"] * 0.202) / 0.50
    pd.testing.assert_series_equal(df["fuel_gas_cost"], expected, check_names=False)
    assert df["fuel_gas_cost"].notna().all()


def test_outputs_follow_the_source_rule_unshifted(fake):
    source = FuelSource(["fake_gas", "fake_carbon"], timezone=WARSAW, issue_time="11:45")
    transformer = FuelCostTransformer(gas="fuel_fake_gas", carbon="fuel_fake_carbon")
    info = InformationSet("11:45", WARSAW).with_source_rules([source, transformer])
    resolved = info.resolve("fuel_gas_cost")
    assert (resolved.rule.kind, resolved.rule.time, resolved.rule.days_before, resolved.rule.timezone) == (
        "published",
        "11:45",
        0,
        WARSAW,
    )
    assert resolved.rule.vintage == "latest_revision"  # the carbon input's: a revised input makes the output revised
    _check(info, OUTPUTS)
    with pytest.raises(InformationSetError, match="fuel_gas_cost"):
        _check(InformationSet("09:00", WARSAW).with_source_rules([source, transformer]), OUTPUTS)


def test_the_latest_input_decides(fake):
    early = FuelSource(["fake_gas"], timezone=WARSAW, issue_time="10:00", prefix="early")
    late = FuelSource(["fake_carbon"], timezone=WARSAW, issue_time="11:45", prefix="late")
    transformer = FuelCostTransformer(gas="early_fake_gas", carbon="late_fake_carbon")
    components = [early, late, transformer]
    assert InformationSet("11:00", WARSAW).with_source_rules(components).resolve("fuel_gas_cost").rule.time == "11:45"
    _check(InformationSet("11:00", WARSAW).with_source_rules(components), ["fuel_gas_fuel_cost"])
    with pytest.raises(InformationSetError, match="fuel_gas_cost"):
        _check(InformationSet("11:00", WARSAW).with_source_rules(components), ["fuel_gas_cost"])
    _check(InformationSet("11:45", WARSAW).with_source_rules(components), ["fuel_gas_cost"])


def test_a_time_past_midnight_is_later_than_the_next_day_s_midnight():
    """24:30 on the day before is 00:30 on D, after an input published at 00:00 on D."""
    rules = {"gas": Availability.published("24:30", 1), "eua": Availability.published("00:00", 0)}
    transformer = FuelCostTransformer(gas="gas", carbon="eua")
    rule = InformationSet("11:45", WARSAW, rules=rules).with_source_rules([transformer]).resolve("fuel_gas_cost").rule
    assert (rule.time, rule.days_before) == ("24:30", 1)


def test_a_copy_knows_the_outputs(fake):
    source = FuelSource(["fake_gas"], timezone=WARSAW, issue_time="11:45")
    info = InformationSet("11:45", WARSAW).with_source_rules([source, FuelCostTransformer(gas="fuel_fake_gas")])
    assert info.copy().resolve("fuel_gas_fuel_cost") == info.resolve("fuel_gas_fuel_cost")
    assert info.copy().resolve("fuel_gas_fuel_cost").rule is not None


def test_the_source_zone_guard_reaches_the_outputs(fake):
    source = FuelSource(["fake_gas"], timezone=WARSAW, issue_time="11:45")
    transformer = FuelCostTransformer(gas="fuel_fake_gas")
    info = InformationSet("11:45", WARSAW).with_source_rules([source, transformer])
    utc = HOURLY_WARSAW.tz_convert("UTC")
    for name in ("fuel_fake_gas", "fuel_gas_fuel_cost"):
        with pytest.raises(InformationSetError, match=f"'{name}' comes from a data source for the market zone"):
            _check(info, [name], utc)


def test_without_the_transformer_or_with_mixed_rules_an_output_needs_its_own_rule(fake):
    source = FuelSource(["fake_gas"], timezone=WARSAW, issue_time="11:45")
    with pytest.raises(InformationSetError, match="fuel_gas_fuel_cost"):
        _check(InformationSet("11:45", WARSAW).with_source_rules([source]), ["fuel_gas_fuel_cost"])
    # a carbon column with a rule of another kind: no input is the latest on every row
    transformer = FuelCostTransformer(gas="fuel_fake_gas", carbon="eua")
    rules = {"eua": Availability.published("19:00", 0)}
    info = InformationSet("11:45", WARSAW, rules=rules).with_source_rules([source, transformer])
    assert info.resolve("fuel_gas_cost").rule is None
    with pytest.raises(InformationSetError, match="fuel_gas_cost"):
        _check(info, ["fuel_gas_cost"])
    # a user's rule on the output's own name decides
    rules["fuel_gas_cost"] = Availability.as_of("11:45", WARSAW)
    _check(InformationSet("11:45", WARSAW, rules=rules).with_source_rules([source, transformer]), ["fuel_gas_cost"])


def test_a_lead_of_an_output_is_refused_like_a_lead_of_its_input(fake):
    # fuel_gas_fuel_cost_d+1 is read through fuel_fake_gas_d+1: the value as known on D+1, after the issue on D
    source = FuelSource(["fake_gas"], timezone=WARSAW, issue_time="11:45")
    transformer = FuelCostTransformer(gas="fuel_fake_gas")
    info = InformationSet("11:45", WARSAW).with_source_rules([source, transformer])
    _check(info, ["fuel_gas_fuel_cost", "fuel_gas_fuel_cost_d-1"])
    for name in ("fuel_fake_gas_d+1", "fuel_gas_fuel_cost_d+1"):
        with pytest.raises(InformationSetError, match=re.escape(name)):
            _check(info, [name])


def test_its_output_reads_its_own_row_only():
    assert FuelCostTransformer(gas="gas").lookback_days() == 0


def test_an_input_that_is_an_output_of_the_same_transformer_is_refused():
    with pytest.raises(ValueError, match="both inputs and outputs"):
        FuelCostTransformer(gas="fuel_gas_fuel_cost")
    FuelCostTransformer(gas="fuel_gas_fuel_cost", prefix="other")


def _derived(rules, **columns):
    """The information set of a transformer over columns with these rules."""
    return InformationSet("11:45", WARSAW, rules=rules).with_source_rules([FuelCostTransformer(**columns)])


def test_inputs_that_read_different_spans_of_their_series_have_no_latest_one():
    """`a_hour_mean` is known at its row's hour and `b_roll7max` at the end of its row's day, whatever their rules share."""
    rule = Availability.realised("1h")
    info = _derived({"a": rule, "b": rule}, gas="a_hour_mean", carbon="b_roll7max")
    assert info.resolve("fuel_gas_fuel_cost").hour_aggregate and info.resolve("fuel_gas_cost").rule is None
    info = _derived({"a": rule, "b": rule}, gas="a_roll7max", carbon="b_roll7max")
    assert info.resolve("fuel_gas_cost_d-1").window == 7
    info = _derived({"a": rule, "b": rule}, gas="a_roll7max", carbon="b_roll30max")
    assert info.resolve("fuel_gas_cost_d-1").rule is None


@pytest.mark.parametrize(
    "gas, carbon, latest",
    [
        (("13:00", 1), ("10:00", 0), ("10:00", 0)),
        (("13:00", 1), ("10:00", 1), ("13:00", 1)),
        (("10:00", -1), ("23:00", 0), ("10:00", -1)),
    ],
)
def test_publications_on_different_days_are_ordered_by_day_and_time(gas, carbon, latest):
    rules = {"g": Availability.published(*gas), "c": Availability.published(*carbon)}
    rule = _derived(rules, gas="g", carbon="c").resolve("fuel_gas_cost_d-1").rule
    assert (rule.time, rule.days_before) == latest
    # delivery days of two zones don't start together, so neither is the later on every row
    rules["c"] = Availability.published(*carbon, day_zone="Europe/Helsinki")
    assert _derived(rules, gas="g", carbon="c").resolve("fuel_gas_cost").rule is None
    rules["c"] = Availability.published(*carbon, day_zone=BRUSSELS)  # the zone a rule without one means
    assert _derived(rules, gas="g", carbon="c").resolve("fuel_gas_cost").rule.time == latest[0]


@pytest.mark.parametrize(
    "gas, carbon, expected",
    [
        ("latest_revision", "snapshot", "latest_revision"),
        ("snapshot", "last_write_stamp", "last_write_stamp"),
        (None, "snapshot", "unknown"),
        ("snapshot", "snapshot", "snapshot"),
    ],
)
def test_the_class_of_an_output_is_that_of_its_weakest_input_not_of_its_latest(gas, carbon, expected):
    rules = {
        "g": Availability.published("10:00", 0, vintage=gas),
        "c": Availability.published("11:00", 0, vintage=carbon),
        "x": Availability.published("11:00", 0, vintage="snapshot"),
    }
    info = _derived(rules, gas="g", carbon="c")
    rows = {row["predictor"]: row for row in vintage_rows(info, "1h", ["fuel_gas_cost_d-1", "x"])}
    assert rows["fuel_gas_cost_d-1"]["class"] == expected
    # the output is a series of its own: a class one input gives it says nothing of the other input
    assert rows["fuel_gas_cost_d-1"]["series"] == "fuel_gas_cost"


def test_outputs_of_outputs_profiles_and_aggregates_are_read_through_to_the_source(fake):
    source = FuelSource(["fake_gas", "fake_carbon"], timezone=WARSAW, issue_time="11:45")
    first = FuelCostTransformer(gas="fuel_fake_gas", carbon="fuel_fake_carbon")
    second = FuelCostTransformer(gas="fuel_gas_cost", prefix="twice")
    info = InformationSet("11:45", WARSAW).with_source_rules([source, first, second])
    names = ["twice_gas_fuel_cost", "twice_gas_fuel_cost_d-1", "twice_gas_fuel_cost_h05", "fuel_gas_cost_day_max_d-1"]
    _check(info, names)
    for name in ("twice_gas_fuel_cost_d+1", "twice_gas_fuel_cost_h05_d+1"):
        with pytest.raises(InformationSetError, match=re.escape(name)):
            _check(info, [name])
    assert info.resolve("twice_gas_fuel_cost_h05").slot == (300, 60)
