"""FuelSource provider THE (Trading Hub Europe): XML parsing, gas-day labels, the release model, errors.

The fake answers copy the real `PricesEnergyImbalance` export (BOM, namespaces, newest gas day first, `xsi:nil`
fields) with synthetic numbers."""

import logging

import numpy as np
import pandas as pd
import pytest
import requests

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel import FuelSourceError, Http, as_known, the
from epftoolbox2.data.sources.fuel import FuelSource

BERLIN = "Europe/Berlin"
SPEC = the.SERIES[0]


def entry(day, vtp, nil_buy=False):
    buy = (
        '<MarginalPriceSystemBuy xsi:nil="true" />'
        if nil_buy
        else f"<MarginalPriceSystemBuy>{vtp + 3}</MarginalPriceSystemBuy>"
    )
    return f"""  <PricesEnergyImbalance>
    <Gasday>{day}</Gasday>
    <PositiveEnergyImbalancePrice>{vtp - 5}</PositiveEnergyImbalancePrice>
    <NegativeEnergyImbalancePrice>{vtp + 5}</NegativeEnergyImbalancePrice>
    <VTPDailyAveragePrice>{vtp}</VTPDailyAveragePrice>
    <VTPDailyAveragePriceSmallAdjPlus>{round(vtp * 1.02, 5)}</VTPDailyAveragePriceSmallAdjPlus>
    <VTPDailyAveragePriceSmallAdjMinus>{round(vtp * 0.98, 5)}</VTPDailyAveragePriceSmallAdjMinus>
    {buy}
    <MarginalPriceSystemSell>{vtp - 5}</MarginalPriceSystemSell>
    <Unit>EUR/MWh</Unit>
  </PricesEnergyImbalance>
"""


def export(prices):
    """`prices`: {gas day: VTP price}; written newest first like the API."""
    body = "".join(
        entry(day, value, nil_buy=i % 2 == 0) for i, (day, value) in enumerate(sorted(prices.items(), reverse=True))
    )
    if not body:
        return (
            '﻿<?xml version="1.0" encoding="utf-8"?>\n<PricesEnergyImbalance xmlns:xsi="http://www.w3.org/2001/'
            'XMLSchema-instance" xmlns:xsd="http://www.w3.org/2001/XMLSchema" />'
        ).encode("utf-8")
    return (
        '﻿<?xml version="1.0" encoding="utf-8"?>\n'
        '<PricesEnergyImbalance xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xmlns:xsd="http://www.w3.org/2001/XMLSchema">\n' + body + "</PricesEnergyImbalance>"
    ).encode("utf-8")


def synthetic(start, end):
    days = pd.date_range(start, end, freq="D")
    return {f"{d:%Y-%m-%d}": 20.0 + i + 0.125 for i, d in enumerate(days)}


class FakeResponse:
    status_code = 200
    reason = "OK"

    def __init__(self, content):
        self.content = content
        self.text = content.decode("utf-8", errors="replace")
        self.headers = {"Content-Type": "application/xml"}

    def json(self):
        raise ValueError("not JSON")


class FakeHttp:
    """Answers like THE: the gas days in [startDate, endDate] that `prices` holds."""

    def __init__(self, prices, raw=None):
        self.prices = prices
        self.raw = raw
        self.calls = []

    def get(self, url, label, params=None, headers=None, ca_bundle=None, timeout=None):
        self.calls.append((url, dict(params or {}), timeout))
        if self.raw is not None:
            return FakeResponse(self.raw)
        lo, hi = params["startDate"], params["endDate"]
        return FakeResponse(export({d: v for d, v in self.prices.items() if lo <= d <= hi}))


class FakeSession:
    def __init__(self, http):
        self.http = http

    def get(self, url, params=None, headers=None, timeout=None, **kwargs):
        assert headers and headers.get("User-Agent")  # the manual makes a User-Agent mandatory
        return self.http.get(url, "session", params=params, timeout=timeout)


@pytest.fixture
def today(monkeypatch):
    monkeypatch.setattr(the, "_today_berlin", lambda: pd.Timestamp("2024-11-08"))


# -- parsing ------------------------------------------------------------------------------------------------------


def test_parse_takes_the_vtp_price_by_gas_day_in_date_order():
    got = the.parse_prices(export({"2024-03-30": 30.5, "2024-03-31": 31.25, "2024-04-01": 32.0}))
    assert list(got.index) == list(pd.DatetimeIndex(["2024-03-30", "2024-03-31", "2024-04-01"]))
    assert got.index.tz is None
    np.testing.assert_array_equal(got.to_numpy(), [30.5, 31.25, 32.0])  # not the imbalance prices (+/-5)


def test_parse_drops_a_nil_price_and_reads_an_empty_export():
    raw = export({"2024-03-30": 30.5}).replace(
        b"<VTPDailyAveragePrice>30.5</VTPDailyAveragePrice>", b'<VTPDailyAveragePrice xsi:nil="true" />'
    )
    assert the.parse_prices(raw).empty
    assert the.parse_prices(export({})).empty


def test_parse_ignores_unknown_elements_and_their_order():
    raw = export({"2024-03-30": 30.5}).replace(b"<Unit>", b"<NewField>1</NewField><Unit>")
    assert the.parse_prices(raw).iloc[0] == 30.5


@pytest.mark.parametrize(
    "raw, match",
    [
        (b'{"title": "One or more validation errors occurred.", "status": 400}', "not XML"),
        (b"<html><body>maintenance</body></html>", "root element"),
        (export({"2024-03-30": 30.5}).replace(b"VTPDailyAveragePrice>", b"VTPPrice>"), "lacks"),
        (export({"2024-03-30": 30.5}).replace(b"2024-03-30", b"30.03.2024"), "Gasday"),
        (export({"2024-03-30": 30.5}).replace(b">30.5<", b">n/a<"), "not a number"),
        (export({"2024-03-30": 30.5}).replace(b"EUR/MWh", b"ct/kWh"), "unit"),
        (
            b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><PricesEnergyImbalance/>',
            "DTD",
        ),
    ],
)
def test_malformed_answers_raise(raw, match):
    with pytest.raises(FuelSourceError, match=match):
        the.parse_prices(raw)


def test_a_gas_day_listed_twice_raises():
    raw = export({"2024-03-30": 30.5}).replace(
        b"</PricesEnergyImbalance>\n</Prices",
        b"</PricesEnergyImbalance>\n" + entry("2024-03-30", 31.0).encode() + b"</Prices",
    )
    with pytest.raises(FuelSourceError, match="twice"):
        the.parse_prices(raw)


# -- fetch --------------------------------------------------------------------------------------------------------


def test_fetch_asks_for_the_gas_days_and_clamps_to_the_market_start(today):
    http = FakeHttp(synthetic("2021-10-01", "2021-10-10"))
    got = the.PROVIDER.fetch(http, the.SERIES, pd.Timestamp("2021-09-01"), pd.Timestamp("2021-10-05"))["the_gas"]
    ((url, params, timeout),) = http.calls
    assert url == the.URL and params == {"startDate": "2021-10-01", "endDate": "2021-10-05"} and timeout >= 60
    assert got.index.min() == pd.Timestamp("2021-10-01") and got.index.max() == pd.Timestamp("2021-10-05")


def test_fetch_before_the_market_area_existed_returns_nothing_without_a_request(today):
    http = FakeHttp({})
    got = the.PROVIDER.fetch(http, the.SERIES, pd.Timestamp("2019-01-01"), pd.Timestamp("2021-09-30"))["the_gas"]
    assert got.empty and http.calls == []


def test_an_empty_answer_for_closed_gas_days_raises(today):
    with pytest.raises(FuelSourceError, match="no VTPDailyAveragePrice"):
        the.PROVIDER.fetch(FakeHttp({}), the.SERIES, pd.Timestamp("2024-10-01"), pd.Timestamp("2024-10-31"))


def test_an_empty_answer_for_days_not_closed_yet_is_fine(today):
    got = the.PROVIDER.fetch(FakeHttp({}), the.SERIES, pd.Timestamp("2024-11-07"), pd.Timestamp("2024-11-08"))
    assert got["the_gas"].empty


# -- release model ------------------------------------------------------------------------------------------------


def test_gas_day_is_known_from_0600_berlin_two_days_later_also_across_the_autumn_switch():
    instants = SPEC.release.instants(pd.DatetimeIndex(["2024-07-10", "2024-10-25", "2024-10-26"]))
    assert list(instants) == [
        pd.Timestamp("2024-07-12 04:00", tz="UTC"),  # 06:00 CEST
        pd.Timestamp("2024-10-27 05:00", tz="UTC"),  # 06:00 CET on the 25-hour day
        pd.Timestamp("2024-10-28 05:00", tz="UTC"),
    ]


def test_as_known_uses_gas_day_d_minus_2_at_a_morning_issue_and_d_minus_3_before_0600():
    obs = pd.Series(
        {pd.Timestamp("2024-03-08"): 8.0, pd.Timestamp("2024-03-09"): 9.0, pd.Timestamp("2024-03-10"): 10.0}
    )
    days = pd.DatetimeIndex(["2024-03-10", "2024-03-11", "2024-03-12"])
    values, ages, _ = as_known(obs, SPEC, SPEC.release, days, "11:45", BERLIN, SPEC.max_age)
    np.testing.assert_array_equal(values, [8.0, 9.0, 10.0])
    np.testing.assert_array_equal(ages, [2.0, 2.0, 2.0])
    early, _, _ = as_known(obs, SPEC, SPEC.release, days, "05:59", BERLIN, SPEC.max_age)
    np.testing.assert_array_equal(early, [np.nan, 8.0, 9.0])
    on_time, _, _ = as_known(obs, SPEC, SPEC.release, days, "06:00", BERLIN, SPEC.max_age)
    np.testing.assert_array_equal(on_time, [8.0, 9.0, 10.0])


def test_fuel_source_end_to_end_with_the_real_http_layer(monkeypatch, today):
    prices = synthetic("2024-10-01", "2024-11-07")
    http = FakeHttp(prices)
    source = FuelSource("the_gas", timezone=BERLIN, freq="1D", issue_time="11:45")
    source.session = FakeSession(http)
    start = pd.Timestamp("2024-10-26", tz=BERLIN).tz_convert("UTC")
    end = pd.Timestamp("2024-10-30", tz=BERLIN).tz_convert("UTC")
    df = source.fetch(start, end)
    local = df.index.tz_convert(BERLIN).tz_localize(None).normalize()
    expected = [prices[f"{d - pd.Timedelta(days=2):%Y-%m-%d}"] for d in local]
    np.testing.assert_array_equal(df["fuel_the_gas"].to_numpy(), expected)
    assert (df["fuel_the_gas_age"] == 2).all()
    ((_, params, _),) = http.calls
    assert params["endDate"] == "2024-10-29"


def test_series_is_in_the_catalogue():
    assert _fuel.CATALOGUE["the_gas"] is SPEC and _fuel.PROVIDERS["the"] is the.PROVIDER
    assert SPEC.release.days_after == 2 and SPEC.release.time == "06:00" and SPEC.release.zone == BERLIN


# -- live ---------------------------------------------------------------------------------------------------------


@pytest.mark.integration
def test_live_recent_gas_days():
    http = Http(requests.Session(), logging.getLogger(__name__))
    today = pd.Timestamp.now(tz=BERLIN).tz_localize(None).normalize()
    got = the.PROVIDER.fetch(http, the.SERIES, today - pd.Timedelta(days=14), today)["the_gas"]
    assert len(got) >= 10
    assert got.index.max() <= today - pd.Timedelta(days=1)  # the running gas day is never in the final report
    assert got.between(1, 500).all()
