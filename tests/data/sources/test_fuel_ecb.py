"""ECB reference-rate provider: real CSV shape with synthetic numbers; no network."""

import logging

import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel._http import FuelSourceError
from epftoolbox2.data.sources._fuel.ecb import PROVIDER, parse_rates
from epftoolbox2.data.sources._fuel.spec import as_known

HEADER = "KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE"
IDS = ["ecb_usd", "ecb_gbp", "ecb_pln", "ecb_czk", "ecb_huf", "ecb_ron", "ecb_sek", "ecb_nok", "ecb_dkk", "ecb_chf"]


def csv(*rows):
    lines = [HEADER] + [f"EXR.D.{c}.EUR.SP00.A,D,{c},EUR,SP00,A,{d},{v}" for c, d, v in rows]
    return "\n".join(lines) + "\n"


class FakeResponse:
    def __init__(self, text):
        self.text, self.status_code, self.headers = text, 200, {}
        self.content = text.encode()


class FakeHttp:
    def __init__(self, text):
        self.text, self.calls = text, []

    def get(self, url, label, params=None, headers=None, ca_bundle=None, timeout=None):
        self.calls.append((url, params))
        return FakeResponse(self.text)


def test_catalogue():
    for sid in IDS:
        s = _fuel.CATALOGUE[sid]
        assert s.unit == f"{s.key} per EUR" and s.period == "day" and s.vintage == "snapshot" and s.max_age == 10
        assert s.release.zone == "Europe/Berlin" and s.release.days_after == 1 and s.history == "1999-01-04"
    assert PROVIDER.attribution == "European Central Bank (ECB Data Portal)"


def test_parse_splits_currencies_sorts_and_skips_empty_values():
    text = csv(
        ("PLN", "2024-03-08", "4.3"),
        ("USD", "2024-03-08", "1.09"),
        ("PLN", "2024-03-07", "4.31"),
        ("PLN", "2000-01-03", ""),  # a 1999-2012 TARGET holiday: row without value (OBS_STATUS H)
    )
    got = parse_rates(text, "x")
    assert list(got["PLN"].index) == [pd.Timestamp("2024-03-07"), pd.Timestamp("2024-03-08")]
    assert list(got["PLN"]) == [4.31, 4.3] and list(got["USD"]) == [1.09]


def test_extra_columns_and_a_bom_are_fine_and_an_empty_body_is_empty():
    text = (
        "﻿"
        + HEADER
        + ",OBS_STATUS,TITLE\n"
        + 'EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,2024-03-08,1.09,A,"US dollar, euro"\n'
    )
    assert list(parse_rates(text, "x")["USD"]) == [1.09]
    assert parse_rates("", "x") == {}


@pytest.mark.parametrize(
    "text",
    [
        "a,b\n1,2\n",  # not the EXR layout
        csv(("USD", "08/03/2024", "1.09")),
        csv(("USD", "2024-03-08", "abc")),
        csv(("USD", "2024-03-08", "1.09"), ("USD", "2024-03-08", "1.10")),
    ],
)
def test_malformed_answers_raise(text):
    with pytest.raises(FuelSourceError):
        parse_rates(text, "x")


def test_fetch_requests_all_currencies_at_once_with_a_margin_before_since():
    specs = [_fuel.CATALOGUE[i] for i in ("ecb_usd", "ecb_pln")]
    http = FakeHttp(csv(("USD", "2024-03-08", "1.09"), ("PLN", "2024-03-08", "4.3")))
    got = PROVIDER.fetch(http, specs, pd.Timestamp("2024-03-09"), pd.Timestamp("2024-03-12"))
    ((url, params),) = http.calls
    assert url.endswith("/EXR/D.PLN+USD.EUR.SP00.A")
    assert params["startPeriod"] == "2024-02-28" and params["endPeriod"] == "2024-03-12"
    assert params["format"] == "csvdata"
    assert list(got["ecb_usd"]) == [1.09] and list(got["ecb_pln"]) == [4.3]


def test_a_missing_currency_raises():
    with pytest.raises(FuelSourceError, match="no PLN rates"):
        PROVIDER.fetch(
            FakeHttp(csv(("USD", "2024-03-08", "1.09"))),
            [_fuel.CATALOGUE["ecb_pln"]],
            pd.Timestamp("2024-03-09"),
            pd.Timestamp("2024-03-12"),
        )
    with pytest.raises(FuelSourceError, match="no USD rates"):
        PROVIDER.fetch(
            FakeHttp(""), [_fuel.CATALOGUE["ecb_usd"]], pd.Timestamp("2024-03-09"), pd.Timestamp("2024-03-12")
        )


def known(rates, days, issue="11:45", zone="Europe/Warsaw"):
    s = _fuel.CATALOGUE["ecb_usd"]
    return as_known(rates, s, s.release, pd.DatetimeIndex(days), issue, zone, s.max_age)


def test_rate_of_day_x_is_used_from_the_next_day_not_on_x_itself():
    rates = pd.Series([1.09, 1.10], index=pd.to_datetime(["2024-03-07", "2024-03-08"]))  # Thu, Fri
    values, ages, _ = known(rates, ["2024-03-07", "2024-03-08", "2024-03-09", "2024-03-11"])
    assert pd.isna(values[0])  # Thursday's issue does not yet have Thursday's 16:00 rate
    assert list(values[1:]) == [1.09, 1.10, 1.10]
    assert list(ages[1:]) == [1.0, 1.0, 3.0]


def test_even_a_late_issue_on_x_does_not_use_the_rate_of_x():
    rates = pd.Series([1.10], index=[pd.Timestamp("2024-03-08")])
    assert pd.isna(known(rates, ["2024-03-08"], issue="23:30")[0][0])


def test_release_follows_berlin_time_across_the_dst_switch():
    s = _fuel.CATALOGUE["ecb_usd"]
    got = s.release.instants(pd.DatetimeIndex(["2024-03-29", "2024-03-30", "2024-10-25"]))
    assert got[0] == pd.Timestamp("2024-03-29 23:00", tz="UTC")  # 00:00 CET on the 30th
    assert got[1] == pd.Timestamp("2024-03-30 23:00", tz="UTC")  # 00:00 CET on the 31st, before the switch
    assert got[2] == pd.Timestamp("2024-10-25 22:00", tz="UTC")  # 00:00 CEST on the 26th


def test_easter_closure_is_carried_and_a_long_gap_goes_stale():
    rates = pd.Series([1.08, 1.09], index=pd.to_datetime(["2024-03-28", "2024-04-02"]))  # Thu before, Tue after Easter
    values, ages, _ = known(rates, ["2024-04-02", "2024-04-03"])
    assert values[0] == 1.08 and ages[0] == 5.0 and values[1] == 1.09
    values, ages, stale = known(rates.iloc[:1], ["2024-04-08", "2024-04-09"])
    assert pd.isna(values[0]) and pd.isna(ages[0])  # 11 days after 03-28 with a limit of 10: value and age blanked
    assert pd.isna(values[1]) and len(stale) == 2


@pytest.mark.integration
def test_live_smoke():
    import requests

    from epftoolbox2.data.sources._fuel import Http

    http = Http(requests.Session(), logging.getLogger("test"))
    today = pd.Timestamp.now().normalize()
    specs = [_fuel.CATALOGUE[i] for i in ("ecb_usd", "ecb_pln", "ecb_chf")]
    got = PROVIDER.fetch(http, specs, today - pd.Timedelta(days=30), today)
    for sid in ("ecb_usd", "ecb_pln", "ecb_chf"):
        series = got[sid]
        assert len(series) >= 15 and series.index.max() <= today and series.index.is_unique
        assert series.between(0.3, 10).all() or sid == "ecb_pln"
    assert got["ecb_pln"].between(3, 6).all()
