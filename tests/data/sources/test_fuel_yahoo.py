"""FuelSource provider `yahoo`: chart answers in Yahoo's real shape with synthetic numbers.

Covers the exchange-local trading-date label (NYMEX bars stamped at 00:00 New York = 04:00/05:00 UTC, LSE bars at
08:00 London), both DST switches, the live bar (never returned, in particular never under an earlier date), null
closes, errors, and the release model on its boundary."""

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.clock import FakeClock, use_clock
from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel import yahoo
from epftoolbox2.data.sources._fuel._http import FuelSourceError, Http
from epftoolbox2.data.sources._fuel.spec import as_known
from epftoolbox2.data.sources.fuel import FuelSource

NY = "America/New_York"
LONDON = "Europe/London"
BRENT = next(s for s in yahoo.SERIES if s.id == "brent_front")
EUA = next(s for s in yahoo.SERIES if s.id == "eua_etc")


def unix(text, zone="UTC"):
    return int(pd.Timestamp(text, tz=zone).timestamp())


def chart(bars, zone=NY, currency="USD", market_time=None, period=None, granularity="1d"):
    """A v8 chart answer. `bars` are (local wall-clock bar start, close) in `zone`; `period` is the
    (start, end) of `currentTradingPeriod.regular` as local wall-clock strings."""
    stamps = [unix(t, zone) for t, _ in bars]
    closes = [c for _, c in bars]
    meta = {
        "currency": currency,
        "symbol": "XX=F",
        "exchangeName": "NYM" if zone == NY else "LSE",
        "instrumentType": "FUTURE",
        "firstTradeDate": stamps[0] if stamps else 0,
        "regularMarketTime": unix(market_time, zone) if market_time else (stamps[-1] if stamps else 0) + 61_000,
        "gmtoffset": -18000 if zone == NY else 0,
        "timezone": "EST" if zone == NY else "GMT",
        "exchangeTimezoneName": zone,
        "dataGranularity": granularity,
        "range": "",
    }
    if period:
        meta["currentTradingPeriod"] = {
            "regular": {"timezone": meta["timezone"], "start": unix(period[0], zone), "end": unix(period[1], zone)}
        }
    result = {
        "meta": meta,
        "indicators": {"quote": [{"close": closes, "open": closes}], "adjclose": [{"adjclose": closes}]},
    }
    if stamps:
        result["timestamp"] = stamps
    return {"chart": {"result": [result], "error": None}}


class FakeResponse:
    def __init__(self, status=200, payload=None, body=None):
        self.status_code = status
        self.reason = {200: "OK", 404: "Not Found", 500: "Internal Server Error"}.get(status, "")
        self.headers = {"content-type": "application/json;charset=utf-8"}
        self.content = body if body is not None else json.dumps(payload).encode()
        self.text = self.content.decode()

    def json(self):
        return json.loads(self.text)


class FakeSession:
    """Answers each GET from `routes` (host substring -> response or list of responses)."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None, **kwargs):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        for key, answer in self.routes.items():
            if key in url:
                return answer.pop(0) if isinstance(answer, list) else answer
        raise AssertionError(f"unexpected URL {url}")


def http_for(routes):
    session = FakeSession(routes)
    return Http(session, logging.getLogger("test_fuel_yahoo")), session


# The week of the US switch to standard time (Sunday 2026-11-01): bars at 04:00 UTC before, 05:00 UTC after.
NYMEX_WEEK = [
    ("2026-10-29 00:00", 70.0),
    ("2026-10-30 00:00", 71.0),
    ("2026-11-01 00:00", None),  # a Sunday row without a value (seen on MTF=F)
    ("2026-11-02 00:00", 72.0),
    ("2026-11-03 00:00", None),  # holiday row
    ("2026-11-04 00:00", 74.0),
]
AFTER_WEEK = "2026-11-08 12:00"  # Sunday: the NYMEX current period is the calendar day, no bar in it


def test_nymex_bars_are_labelled_with_the_new_york_date_across_the_dst_switch():
    payload = chart(NYMEX_WEEK, period=("2026-11-08 00:00", "2026-11-08 23:59"))
    stamps = payload["chart"]["result"][0]["timestamp"]
    assert pd.Timestamp(stamps[1], unit="s").hour == 4 and pd.Timestamp(stamps[3], unit="s").hour == 5
    got = yahoo.parse_chart(payload, "BZ=F", "USD", now=pd.Timestamp(AFTER_WEEK, tz=NY))
    assert list(got.index) == list(pd.DatetimeIndex(["2026-10-29", "2026-10-30", "2026-11-02", "2026-11-04"]))
    assert list(got) == [70.0, 71.0, 72.0, 74.0]  # null closes are not observations
    assert got.index.tz is None


def test_lse_bars_are_labelled_with_the_london_date_across_the_dst_switch():
    # UK back to GMT on Sunday 2026-10-25: 08:00 London is 07:00 UTC before, 08:00 UTC after
    bars = [("2026-10-22 08:00", 80.0), ("2026-10-23 08:00", 81.0), ("2026-10-26 08:00", 82.0)]
    payload = chart(bars, zone=LONDON, currency="EUR", period=("2026-10-26 08:00", "2026-10-26 16:30"))
    got = yahoo.parse_chart(payload, "CO2.L", "EUR", now=pd.Timestamp("2026-10-27 09:00", tz=LONDON))
    assert list(got.index) == list(pd.DatetimeIndex(["2026-10-22", "2026-10-23", "2026-10-26"]))


def test_the_label_is_the_exchange_date_not_the_utc_date():
    # 21:00 New York on 2026-11-04 is 02:00 UTC on 2026-11-05
    payload = chart([("2026-11-04 21:00", 5.0)], period=("2026-11-08 00:00", "2026-11-08 23:59"))
    got = yahoo.parse_chart(payload, "X=F", now=pd.Timestamp(AFTER_WEEK, tz=NY))
    assert list(got.index) == [pd.Timestamp("2026-11-04")]


def test_the_live_evening_bar_is_never_labelled_with_the_previous_date():
    # Monday 20:00 New York: Monday's session ended at 17:00; the live bar (Tuesday's session, opened 18:00) is
    # stamped with the last trade time, i.e. on Monday's calendar date.
    bars = [("2026-11-02 00:00", 72.0), ("2026-11-02 20:00", 99.0)]
    payload = chart(bars, market_time="2026-11-02 20:00", period=("2026-11-02 00:00", "2026-11-02 23:59"))
    evening = yahoo.parse_chart(payload, "BZ=F", now=pd.Timestamp("2026-11-02 20:00", tz=NY))
    assert 99.0 not in evening.to_numpy()
    assert evening.empty  # Monday's bar too: its calendar-day period has not ended yet
    # after midnight New York (06:00 Brussels) the current period is Tuesday's and Monday's bar is complete
    payload = chart(bars, market_time="2026-11-03 00:30", period=("2026-11-03 00:00", "2026-11-03 23:59"))
    payload["chart"]["result"][0]["timestamp"][1] = unix("2026-11-03 00:30", NY)
    night = yahoo.parse_chart(payload, "BZ=F", now=pd.Timestamp("2026-11-03 00:30", tz=NY))
    assert night.to_dict() == {pd.Timestamp("2026-11-02"): 72.0}


def test_a_bar_stamped_with_the_last_trade_is_dropped_even_without_a_trading_period():
    bars = [("2026-11-05 00:00", 1.0), ("2026-11-06 11:50:45", 2.0)]
    got = yahoo.parse_chart(chart(bars, market_time="2026-11-06 11:50:45"), "TTF=F")
    assert got.to_dict() == {pd.Timestamp("2026-11-05"): 1.0}


def test_friday_lse_bar_is_kept_over_the_weekend_but_not_during_its_session():
    bars = [("2026-11-05 08:00", 84.0), ("2026-11-06 08:00", 83.0)]
    friday = ("2026-11-06 08:00", "2026-11-06 16:30")  # what Yahoo still reports on Sunday
    payload = chart(bars, zone=LONDON, currency="EUR", market_time="2026-11-06 15:33", period=friday)
    sunday = yahoo.parse_chart(payload, "CO2.L", "EUR", now=pd.Timestamp("2026-11-08 14:00", tz=LONDON))
    assert list(sunday) == [84.0, 83.0]
    midday = yahoo.parse_chart(payload, "CO2.L", "EUR", now=pd.Timestamp("2026-11-06 12:00", tz=LONDON))
    assert list(midday) == [84.0]


def test_two_complete_bars_on_one_trading_day_raise():
    bars = [("2026-11-04 00:00", 1.0), ("2026-11-04 09:30", 2.0)]
    with pytest.raises(FuelSourceError, match="two complete bars"):
        yahoo.parse_chart(chart(bars), "BZ=F", now=pd.Timestamp(AFTER_WEEK, tz=NY))


@pytest.mark.parametrize(
    "mutate, message",
    [
        (
            lambda p: p.update({"chart": {"result": None, "error": {"code": "Bad Request", "description": "bad"}}}),
            "bad",
        ),
        (lambda p: p.update({"chart": {"result": [], "error": None}}), "no chart result"),
        (lambda p: p.pop("chart"), "no 'chart'"),
        (lambda p: p["chart"]["result"][0]["meta"].update({"currency": "GBp"}), "quoted in 'GBp'"),
        (lambda p: p["chart"]["result"][0]["meta"].update({"exchangeTimezoneName": "Mars/Base"}), "time zone"),
        (lambda p: p["chart"]["result"][0]["meta"].update({"dataGranularity": "1mo"}), "daily bars"),
        (lambda p: p["chart"]["result"][0]["indicators"]["quote"][0]["close"].pop(), "does not match"),
        (lambda p: p["chart"]["result"][0]["indicators"].pop("quote"), "indicators"),
        (lambda p: p["chart"]["result"][0]["indicators"]["quote"][0]["close"].__setitem__(0, "x"), "non-numeric"),
    ],
)
def test_malformed_answers_raise(mutate, message):
    payload = chart(NYMEX_WEEK)
    mutate(payload)
    with pytest.raises(FuelSourceError, match=message):
        yahoo.parse_chart(payload, "BZ=F", "USD", now=pd.Timestamp(AFTER_WEEK, tz=NY))


def test_an_answer_without_bars_is_empty():
    got = yahoo.parse_chart(chart([]), "MTF=F", "USD")
    assert got.empty


# -- fetch --------------------------------------------------------------------------------------------------------


def test_fetch_requests_only_the_range_with_a_day_of_margin():
    http, session = http_for({"query1": FakeResponse(payload=chart(NYMEX_WEEK))})
    got = yahoo.PROVIDER.fetch(http, [BRENT], pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-04"))
    url, params, headers = session.calls[0]
    assert url == "https://query1.finance.yahoo.com/v8/finance/chart/BZ=F"
    assert params == {"period1": unix("2026-10-28"), "period2": unix("2026-11-06"), "interval": "1d"}
    assert "epftoolbox2" in headers["User-Agent"]  # the plain, honest client name works
    assert got["brent_front"].index.max() <= pd.Timestamp("2026-11-04")


def test_unknown_ticker_raises_with_the_ticker_named():
    body = {"chart": {"result": None, "error": {"code": "Not Found", "description": "No data found"}}}
    http, session = http_for({"query1": FakeResponse(404, body)})
    with pytest.raises(FuelSourceError, match="HTTP 404.*unknown or delisted ticker 'BZ=F'"):
        yahoo.PROVIDER.fetch(http, [BRENT], pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-04"))
    assert len(session.calls) == 1  # no fallback host for a 404


def test_server_errors_fall_back_to_query2():
    http, session = http_for({"query1": FakeResponse(500, {}), "query2": FakeResponse(payload=chart(NYMEX_WEEK))})
    with use_clock(FakeClock("2026-11-08")):  # the retries on the first host wait on this clock
        got = yahoo.PROVIDER.fetch(http, [BRENT], pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-04"))
    assert "query2" in session.calls[-1][0] and len(got["brent_front"]) == 4


def test_non_json_answer_raises():
    http, _ = http_for({"query1": FakeResponse(body=b"<html>consent</html>")})
    with pytest.raises(FuelSourceError, match="not JSON"):
        yahoo.PROVIDER.fetch(http, [BRENT], pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-04"))


def test_a_week_without_complete_bars_warns(caplog):
    frozen = [("2026-11-02 00:00", None), ("2026-11-03 00:00", None)]
    http, _ = http_for({"query1": FakeResponse(payload=chart(frozen))})
    api2 = next(s for s in yahoo.SERIES if s.id == "api2_front")
    with caplog.at_level(logging.WARNING):
        got = yahoo.PROVIDER.fetch(http, [api2], pd.Timestamp("2026-10-25"), pd.Timestamp("2026-11-04"))
    assert got["api2_front"].empty and "no complete daily bar" in caplog.text


def test_catalogue_entries():
    assert {s.id for s in yahoo.SERIES} == {"brent_front", "api2_front", "eua_etc"}
    assert "ttf_front" not in _fuel.CATALOGUE  # Yahoo serves no daily TTF=F history (2026-11-08)
    for spec in yahoo.SERIES:
        assert spec.provider == "yahoo" and spec.vintage == "latest_revision" and spec.max_age == 10
        assert (spec.release.days_after, spec.release.time, spec.release.zone) == (1, "06:00", "Europe/Brussels")
        assert _fuel.CATALOGUE[spec.id] is spec


# -- release model --------------------------------------------------------------------------------------------------


def test_trading_day_is_known_from_06_00_brussels_the_next_day():
    obs = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-11-05", "2026-11-06"]))  # Thursday, Friday
    days = pd.DatetimeIndex(["2026-11-06", "2026-11-07", "2026-11-09"])
    early, _, _ = as_known(obs, BRENT, BRENT.release, days, "05:59", "Europe/Brussels", 10)
    late, ages, _ = as_known(obs, BRENT, BRENT.release, days, "06:00", "Europe/Brussels", 10)
    np.testing.assert_array_equal(early, [np.nan, 1.0, 2.0])
    np.testing.assert_array_equal(late, [1.0, 2.0, 2.0])
    np.testing.assert_array_equal(ages, [1.0, 1.0, 3.0])


def test_release_on_the_eu_dst_switch_day_is_06_00_local():
    obs = pd.Series([1.0], index=pd.DatetimeIndex(["2026-10-24"]))
    instant = BRENT.release.instants(obs.index)[0]
    assert instant == pd.Timestamp("2026-10-25 05:00", tz="UTC")  # 06:00 CET, after the switch


def test_fuel_source_end_to_end_uses_friday_settlement_on_monday(monkeypatch):
    bars = [("2026-11-04 00:00", 74.0), ("2026-11-05 00:00", 75.0), ("2026-11-06 00:00", 76.0)]
    session = FakeSession(
        {"query1": FakeResponse(payload=chart(bars, period=("2026-11-08 00:00", "2026-11-08 23:59")))}
    )
    source = FuelSource("brent_front", timezone="Europe/Warsaw", freq="1D")
    monkeypatch.setattr(source, "session", session)  # every bar starts before the current (Sunday) period
    start = pd.Timestamp("2026-11-05", tz="Europe/Warsaw").tz_convert("UTC")
    end = pd.Timestamp("2026-11-10", tz="Europe/Warsaw").tz_convert("UTC")
    df = source.fetch(start, end)
    local = df.index.tz_convert("Europe/Warsaw").strftime("%Y-%m-%d")
    values = dict(zip(local, df["fuel_brent_front"]))
    ages = dict(zip(local, df["fuel_brent_front_age"]))
    assert values == {
        "2026-11-05": 74.0,
        "2026-11-06": 75.0,
        "2026-11-07": 76.0,
        "2026-11-08": 76.0,
        "2026-11-09": 76.0,
    }
    assert ages["2026-11-09"] == 3.0


# -- live -----------------------------------------------------------------------------------------------------------


@pytest.mark.integration
def test_live_yahoo_recent_bars():
    import requests

    http = Http(requests.Session(), logging.getLogger("test_fuel_yahoo"))
    today = pd.Timestamp(dt.date.today())
    got = yahoo.PROVIDER.fetch(http, [BRENT, EUA], today - pd.Timedelta(days=20), today)
    brent, eua = got["brent_front"], got["eua_etc"]
    assert len(brent) >= 5 and len(eua) >= 5
    assert brent.between(10, 300).all() and eua.between(1, 300).all()
    assert brent.index.max() <= today and eua.index.max() <= today
    assert set(brent.index.weekday) <= {0, 1, 2, 3, 4} and set(eua.index.weekday) <= {0, 1, 2, 3, 4}
