"""Eurostat Comext provider: SDMX-CSV parsing, unit value, release model. Offline, synthetic numbers."""

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources import fuel as fuel_module
from epftoolbox2.data.sources._fuel import FuelSourceError
from epftoolbox2.data.sources._fuel.eurostat import PROVIDER, parse_csv, unit_value
from epftoolbox2.data.sources._fuel.spec import as_known
from epftoolbox2.data.sources.fuel import FuelSource

HEADER = "DATAFLOW,LAST UPDATE,freq,reporter,partner,product,flow,indicators,TIME_PERIOD,OBS_VALUE\n"


def csv_text(rows):
    return HEADER + "".join(
        f"ESTAT:DS-045409(1.0),16/10/26 11:00:00,M,{rep},WORLD,27011900,1,{ind},{per},{val}\n"
        for rep, ind, per, val in rows
    )


def rows(rep, value_per_t, tonnes, months):
    out = []
    for ind in ("VALUE_IN_EUROS", "QUANTITY_IN_100KG"):
        for m, t in zip(months, tonnes):
            out.append((rep, ind, m, round(value_per_t * t, 0) if ind == "VALUE_IN_EUROS" else f"{t * 10:.2f}"))
    return out


MONTHS = ["2026-05", "2026-06", "2026-07"]
GOOD = csv_text(rows("DE", 100.0, [1000, 2000, 4000], MONTHS) + rows("PL", 80.0, [500, 600, 700], MONTHS))


class Resp:
    def __init__(self, text):
        self.text = text


class FakeHttp:
    def __init__(self, text):
        self.text, self.calls = text, []

    def get(self, url, label, params=None, headers=None, ca_bundle=None, timeout=None):
        self.calls.append((url, params))
        return Resp(self.text)


def spec(sid):
    return _fuel.CATALOGUE[sid]


def test_unit_value_is_eur_per_tonne_from_100kg_quantity():
    http = FakeHttp(GOOD)
    got = PROVIDER.fetch(
        http,
        [spec("eurostat_coal_uv_de"), spec("eurostat_coal_uv_pl")],
        pd.Timestamp("2026-05-01"),
        pd.Timestamp("2026-11-08"),
    )
    np.testing.assert_allclose(got["eurostat_coal_uv_de"].to_numpy(), [100.0, 100.0, 100.0])
    np.testing.assert_allclose(got["eurostat_coal_uv_pl"].to_numpy(), [80.0] * 3)
    assert list(got["eurostat_coal_uv_de"].index) == [pd.Timestamp(f"2026-0{m}-01") for m in (5, 6, 7)]
    ((url, params),) = http.calls
    assert "M.DE+PL.WORLD.27011900.1.VALUE_IN_EUROS+QUANTITY_IN_100KG" in url
    assert params == {"startPeriod": "2026-05", "format": "SDMX-CSV"}


def test_zero_or_missing_quantity_gives_nan_not_inf():
    value = pd.Series([100.0, 50.0, 70.0], index=pd.date_range("2026-01-01", periods=3, freq="MS"))
    quantity = pd.Series([10.0, 0.0], index=value.index[:2])  # tonnes = 1.0, 0.0; third month absent
    uv = unit_value(value, quantity)
    assert uv.tolist() == [100.0] and uv.index[0] == pd.Timestamp("2026-01-01")


def test_malformed_answers_raise():
    with pytest.raises(FuelSourceError, match="header"):
        parse_csv("a,b\n1,2\n")
    with pytest.raises(FuelSourceError, match="unparsable"):
        parse_csv(csv_text([("DE", "VALUE_IN_EUROS", "July", 1)]))
    with pytest.raises(FuelSourceError, match="duplicate"):
        parse_csv(csv_text([("DE", "VALUE_IN_EUROS", "2026-07", 1)] * 2))
    only_value = csv_text([r for r in rows("DE", 1.0, [1], ["2026-07"]) if r[1] == "VALUE_IN_EUROS"])
    with pytest.raises(FuelSourceError, match="QUANTITY"):
        PROVIDER.fetch(
            FakeHttp(only_value), [spec("eurostat_coal_uv_de")], pd.Timestamp("2020-01-01"), pd.Timestamp("2026-11-08")
        )


def test_recent_empty_answer_is_an_empty_series():
    got = PROVIDER.fetch(
        FakeHttp(HEADER), [spec("eurostat_coal_uv_de")], pd.Timestamp.now().normalize(), pd.Timestamp.now().normalize()
    )
    assert got["eurostat_coal_uv_de"].empty


def test_release_is_day_25_of_month_plus_three():
    obs = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-06-01", "2026-07-01"]))
    s = spec("eurostat_coal_uv_de")
    days = pd.DatetimeIndex(["2026-09-24", "2026-09-25", "2026-10-24", "2026-10-25"])
    values, ages, _ = as_known(obs, s, s.release, days, "11:45", "UTC", s.max_age)
    np.testing.assert_array_equal(values, [np.nan, 1.0, 1.0, 2.0])
    assert ages[1] == 87 and ages[3] == 86


def test_max_age_survives_the_gap_between_releases():
    # July is current from 25 Oct; August arrives 25 Nov. On 24 Nov July is 116 days old: must still be usable.
    obs = pd.Series([2.0], index=pd.DatetimeIndex(["2026-07-01"]))
    s = spec("eurostat_coal_uv_de")
    values, ages, _ = as_known(obs, s, s.release, pd.DatetimeIndex(["2026-11-24"]), "11:45", "UTC", s.max_age)
    assert values[0] == 2.0 and ages[0] == 116 and s.max_age > 116


def test_end_to_end_through_fuelsource(monkeypatch):
    monkeypatch.setattr(fuel_module, "Http", lambda session, logger: FakeHttp(GOOD))
    df = FuelSource(["eurostat_coal_uv_pl"], timezone="UTC", freq="1D").fetch(
        pd.Timestamp("2026-09-24", tz="UTC"), pd.Timestamp("2026-09-26", tz="UTC")
    )
    # June is released 25 Sep: on 24 Sep only May (uv 80) is known, on 25 Sep June (uv 80 too), so use ages
    assert df["fuel_eurostat_coal_uv_pl_age"].tolist() == [116, 87]


def test_catalogue_entries():
    for sid in ("eurostat_coal_uv_de", "eurostat_coal_uv_pl"):
        s = spec(sid)
        assert s.unit == "EUR/t" and s.vintage == "latest_revision" and s.revision_days > 0 and s.max_age >= 120
        assert s.release.months_after == 3 and s.release.day_of_month == 25


@pytest.mark.integration
def test_live_comext():
    import logging

    import requests

    from epftoolbox2.data.sources._fuel import Http

    http = Http(requests.Session(), logging.getLogger("test"))
    today = pd.Timestamp.now().normalize()
    got = PROVIDER.fetch(
        http, [spec("eurostat_coal_uv_de"), spec("eurostat_coal_uv_pl")], today - pd.Timedelta(days=400), today
    )
    for sid, series in got.items():
        assert len(series) >= 6 and series.index[-1] <= today
        assert series.between(20, 1000).all(), sid
