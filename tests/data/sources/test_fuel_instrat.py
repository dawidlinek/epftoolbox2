"""Instrat EUA auction provider: real answer shape with synthetic numbers; no network."""

import json
import logging

import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel._http import FuelSourceError
from epftoolbox2.data.sources._fuel.instrat import PROVIDER, parse_auctions
from epftoolbox2.data.sources._fuel.spec import as_known

SERIES = _fuel.CATALOGUE["eua_auction"]


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload, self.status_code, self.headers = payload, status_code, {}

    def json(self):
        if isinstance(self.payload, str):
            return json.loads(self.payload)
        return self.payload


class FakeHttp:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def get(self, url, label, params=None, headers=None, ca_bundle=None, timeout=None):
        self.calls.append((url, params))
        return FakeResponse(self.payload)


def row(date, price=50.0, indeks="t3pa", volume=1000000):
    return {"price": price, "date": date, "indeks": indeks, "volume": volume}


def test_catalogue_entry():
    assert SERIES.unit == "EUR/tCO2" and SERIES.period == "day" and SERIES.vintage == "snapshot"
    assert SERIES.max_age == 35 and SERIES.release.zone == "Europe/Brussels" and SERIES.release.days_after == 1
    assert "Instrat" in PROVIDER.attribution


def test_parse_labels_with_the_berlin_date_and_keeps_only_t3pa():
    payload = [
        row("2012-01-03T10:02:00Z", 6.0, "t2pa"),
        row("2024-01-09T10:00:18Z", 70.0),  # winter: 11:00 Berlin
        row("2024-07-09T09:00:41Z", 80.0),  # summer: 11:00 CEST is 09:00Z
        row("2024-07-10T22:30:00Z", 81.0),  # 00:30 CEST on the 11th: the Berlin date, not the UTC one
    ]
    got = parse_auctions(payload, "x")
    assert list(got.index) == [pd.Timestamp("2024-01-09"), pd.Timestamp("2024-07-09"), pd.Timestamp("2024-07-11")]
    assert list(got) == [70.0, 80.0, 81.0]


def test_two_auctions_on_one_day_are_volume_weighted():
    payload = [
        row("2012-11-13T10:01:00Z", 8.0, volume=1000),
        row("2012-11-13T14:01:00Z", 9.0, volume=3000),
        row("2012-11-13T10:01:00Z", 99.0, "t2pa"),
    ]
    got = parse_auctions(payload, "x")
    assert got.index.is_unique and got.iloc[0] == pytest.approx(8.75)


def test_zero_volume_falls_back_to_the_plain_mean():
    got = parse_auctions([row("2024-01-09T10:00:00Z", 1.0, volume=0), row("2024-01-09T14:00:00Z", 3.0, volume=0)], "x")
    assert got.iloc[0] == 2.0


@pytest.mark.parametrize(
    "payload",
    [
        {"detail": "oops"},
        [{"price": 1.0, "date": "2024-01-09T10:00:00Z", "indeks": "t3pa"}],  # no volume
        [row("2024-01-09T10:00:00Z", indeks="t4pa")],  # a product that is not known
        [row("2024-01-09 10:00:00")],  # no time zone
        [row("not a date")],
        [{"price": "n/a", "date": "2024-01-09T10:00:00Z", "indeks": "t3pa", "volume": 1}],
    ],
)
def test_malformed_answers_raise(payload):
    with pytest.raises(FuelSourceError):
        parse_auctions(payload, "x")


def test_non_json_answer_raises():
    with pytest.raises(FuelSourceError, match="not JSON"):
        PROVIDER.fetch(FakeHttp("<html>"), [SERIES], pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"))


def test_fetch_asks_for_iso_timestamps_and_an_exclusive_end():
    http = FakeHttp([row("2024-01-09T10:00:18Z", 70.0)])
    got = PROVIDER.fetch(http, [SERIES], pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-12"))
    ((url, params),) = http.calls
    assert url.endswith("/api/v2/prices/co2")
    assert params == {"date_from": "2024-01-04T00:00:00Z", "date_to": "2024-01-14T00:00:00Z"}
    assert list(got["eua_auction"]) == [70.0]


def test_a_long_range_without_auctions_raises_but_a_short_one_is_empty():
    with pytest.raises(FuelSourceError, match="no auctions"):
        PROVIDER.fetch(FakeHttp([]), [SERIES], pd.Timestamp("2024-01-01"), pd.Timestamp("2024-06-01"))
    got = PROVIDER.fetch(FakeHttp([]), [SERIES], pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05"))
    assert got["eua_auction"].empty


def known(prices, days, issue="11:45"):
    return as_known(prices, SERIES, SERIES.release, pd.DatetimeIndex(days), issue, "Europe/Warsaw", SERIES.max_age)


def test_release_boundary_friday_auction_is_known_on_saturday_not_before():
    prices = parse_auctions([row("2024-03-08T10:00:20Z", 60.0), row("2024-03-11T10:00:10Z", 61.0)], "x")
    values, ages, _ = known(prices, ["2024-03-08", "2024-03-09", "2024-03-11", "2024-03-12"])
    # Fri 8th issue sees nothing (first auction), Sat the 8th's result, Mon still Friday's, Tue Monday's
    assert pd.isna(values[0]) and values[1] == 60.0 and values[2] == 60.0 and values[3] == 61.0
    assert list(ages[1:]) == [1.0, 3.0, 1.0]


def test_release_exactly_at_midnight_brussels_counts_on_the_switch_day():
    prices = pd.Series([60.0], index=[pd.Timestamp("2024-03-29")])
    values, _, _ = known(prices, ["2024-03-30"], issue="00:00")
    assert values[0] == 60.0  # 00:00 Brussels on the 30th is not after the issue instant


def test_january_break_is_stale_after_35_days_and_recovers_when_the_next_auction_is_released():
    prices = pd.Series([30.0, 33.0], index=pd.to_datetime(["2020-12-14", "2021-01-29"]))
    days = pd.date_range("2020-12-15", "2021-01-30", freq="D")
    values, ages, stale = known(prices, days)
    assert values[0] == 30.0 and ages[0] == 1.0
    assert values[34] == 30.0 and ages[34] == 35.0  # 2021-01-18, the last carried day
    assert pd.isna(values[35]) and pd.isna(ages[35])  # 2021-01-19 on: NaN, and so is the age
    assert pd.isna(values[-2]) and len(stale) == 11  # 2021-01-29: its own result is released on the 30th
    assert values[-1] == 33.0


def test_fuelsource_end_to_end(monkeypatch):
    from epftoolbox2.data.sources.fuel import FuelSource

    class Session:
        def get(self, url, **kwargs):
            class R:
                status_code = 200
                headers = {}

                def json(self):
                    return [row("2024-03-08T10:00:20Z", 60.0), row("2024-03-11T10:00:10Z", 61.0)]

            return R()

    source = FuelSource("eua_auction", timezone="Europe/Warsaw", freq="1D")
    source.session = Session()
    frame = source.fetch(pd.Timestamp("2024-03-07", tz="UTC"), pd.Timestamp("2024-03-13", tz="UTC"))
    values = frame["fuel_eua_auction"]
    by_day = values.groupby(values.index.tz_convert("Europe/Warsaw").date).first()
    got = {str(d): v for d, v in by_day.items()}
    assert pd.isna(got["2024-03-08"])  # Friday's own auction is released at 00:00 Brussels on Saturday
    assert got["2024-03-09"] == 60.0 and got["2024-03-11"] == 60.0 and got["2024-03-12"] == 61.0


@pytest.mark.integration
def test_live_smoke():
    import requests

    from epftoolbox2.data.sources._fuel import Http

    http = Http(requests.Session(), logging.getLogger("test"))
    today = pd.Timestamp.now().normalize()
    got = PROVIDER.fetch(http, [SERIES], today - pd.Timedelta(days=60), today)["eua_auction"]
    assert len(got) > 10 and got.index.max() <= today
    assert got.between(5, 500).all() and got.index.is_unique and got.index.is_monotonic_increasing
