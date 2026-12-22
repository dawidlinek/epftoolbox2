"""FuelSource provider MIBGAS: yearly CSV and xlsx parsing, trading-day labels, year selection, the release model.

The fake files copy the real layout (CSV: issue-stamp line, `;` with a trailing separator, CRLF, dd/mm/yyyy, other
products, an empty newest price; xlsx: Disclaimer/Definitions sheets, multi-line headers, datetime cells) with
synthetic numbers."""

import io
import logging

import numpy as np
import openpyxl
import pandas as pd
import pytest
import requests

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel import FuelSourceError, Http, as_known, mibgas
from epftoolbox2.data.sources.fuel import FuelSource

MADRID = "Europe/Madrid"
SPEC = mibgas.SERIES[0]
CSV_HEADER = (
    'Trading day;Product;Place of delivery;Area;First Day Delivery;Last Day Delivery;"MIBGAS Daily Price [EUR/MWh]";'
)


def price(day):
    """Synthetic price of trading day `day`: 30 + day of year / 100 + 0.01 * year offset (unique per day)."""
    day = pd.Timestamp(day)
    return round(30 + day.dayofyear / 100 + (day.year - 2015) * 0.001, 3)


def csv_file(days, empty_last=False, stamp="08/11/2026 - 09:32", delivery_shift=1):
    lines = [f"Fecha Emisión :{stamp};", CSV_HEADER]
    for i, day in enumerate(sorted(pd.DatetimeIndex(days), reverse=True)):
        delivery = day + pd.Timedelta(days=delivery_shift)
        value = "" if (empty_last and i == 0) else f"{price(day)}"
        lines.append(f"{day:%d/%m/%Y};GDAES_D+1;PVB;ES;{delivery:%d/%m/%Y};{delivery:%d/%m/%Y};{value};")
        if day.weekday() < 5:
            lines.append(f"{day:%d/%m/%Y};GMAES;PVB;ES;01/12/2026;31/12/2026;{price(day) + 50};")
            lines.append(f"{day:%d/%m/%Y};GYES_Y+1;PVB;ES;01/01/2027;31/12/2027;{price(day) + 60};")
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def xlsx_file(days, sheet="Trading Data PVB&VTP", price_header="Last Daily Price\n[EUR/MWh]", no_trade=()):
    book = openpyxl.Workbook()
    book.active.title = "Disclaimer"
    book["Disclaimer"].append(["La información ... puede ser utilizada libremente ..."])
    book.create_sheet("Definitions").append([None, "Units", "Definition"])
    ws = book.create_sheet(sheet)
    ws.append(
        [
            "Trading day",
            "Product",
            "Place of delivery",
            "Area",
            "First Day Delivery",
            "Last Day Delivery",
            "Daily Reference Price\n[EUR/MWh]",
            "Daily Auction Price\n[EUR/MWh]",
            price_header,
        ]
    )
    for day in sorted(pd.DatetimeIndex(days), reverse=True):
        d, nxt = day.to_pydatetime(), (day + pd.Timedelta(days=1)).to_pydatetime()
        ws.append([d, "GWDES", "PVB", "ES", d, d, price(day) - 1, None, price(day) - 1])
        last = None if day in pd.DatetimeIndex(no_trade) else price(day)
        ws.append([d, "GDAES_D+1", "PVB", "ES", nxt, nxt, price(day) + 7, price(day) + 8, last])
        ws.append([d, "GDAES_D+2", "PVB", "ES", nxt, nxt, price(day) + 2, None, price(day) + 2])
    book.create_sheet("Indices").append(["Delivery day", "Area", "MIBGAS Index\n[EUR/MWh]"])
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def year_days(year, today=pd.Timestamp("2026-11-08")):
    """The trading days a real yearly CSV holds: the 366 days up to its last day (31/12, or today)."""
    last = min(pd.Timestamp(f"{year}-12-31"), today)
    return pd.date_range(end=last, periods=366, freq="D")


class FakeResponse:
    status_code = 200
    reason = "OK"

    def __init__(self, content):
        self.content = content
        self.text = content.decode("utf-8", errors="replace") if content[:2] != b"PK" else ""
        self.headers = {"Content-Type": "application/octet-stream"}

    def json(self):
        raise ValueError("not JSON")


class FakeHttp:
    """Serves `files` {(year, ext): bytes}; any other file is a 404 like the real site."""

    def __init__(self, files):
        self.files = files
        self.calls = []
        self.logger = logging.getLogger(__name__)

    def get(self, url, label, params=None, headers=None, ca_bundle=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        name = url.rsplit("/", 1)[-1]  # MIBGAS_Data_2026.csv
        year, ext = int(name[12:16]), name.rsplit(".", 1)[-1]
        assert params == {"path": f"AGNO_{year}/XLS"}
        if (year, ext) not in self.files:
            raise FuelSourceError(f"FuelSource: {label} failed with HTTP 404 Not Found")
        return FakeResponse(self.files[(year, ext)])


class FakeSession:
    def __init__(self, http):
        self.http = http

    def get(self, url, params=None, headers=None, timeout=None, **kwargs):
        return self.http.get(url, "session", params=params, timeout=timeout)


@pytest.fixture
def today(monkeypatch):
    def set_today(day):
        monkeypatch.setattr(mibgas, "_today_madrid", lambda: pd.Timestamp(day))

    set_today("2026-11-08")
    return set_today


def fetched(http, since, until):
    return mibgas.PROVIDER.fetch(http, mibgas.SERIES, pd.Timestamp(since), pd.Timestamp(until))["mibgas_es"]


# -- parsing ------------------------------------------------------------------------------------------------------


def test_csv_gives_the_day_ahead_price_by_trading_day_and_drops_other_products():
    days = pd.date_range("2026-11-02", "2026-11-08")
    got = mibgas.parse_csv(csv_file(days, empty_last=True))
    assert list(got.index) == list(days) and got.index.tz is None
    np.testing.assert_array_equal(got.to_numpy()[:-1], [price(d) for d in days[:-1]])
    assert np.isnan(got.iloc[-1])  # today's session has no price yet


def test_xlsx_gives_the_last_price_of_the_day_ahead_product():
    days = pd.date_range("2016-01-01", "2016-01-10")
    got = mibgas.parse_xlsx(xlsx_file(days, sheet="Trading Data", no_trade=["2016-01-03"]))
    assert list(got.index) == list(days)
    assert np.isnan(got[pd.Timestamp("2016-01-03")])  # no trade: no last price, never the reference price
    assert got[pd.Timestamp("2016-01-04")] == price("2016-01-04")


def test_xlsx_of_later_years_names_the_column_last_price():
    got = mibgas.parse_xlsx(xlsx_file(pd.date_range("2021-01-01", "2021-01-03"), price_header="Last Price\n[EUR/MWh]"))
    assert got.iloc[0] == price("2021-01-01")


@pytest.mark.parametrize(
    "content, match",
    [
        (b"<!DOCTYPE html><html><body>Page not found</body></html>", "header"),
        (csv_file(["2026-11-02"]).replace(b'"MIBGAS Daily Price [EUR/MWh]"', b"Price"), "columns"),
        (csv_file(["2026-11-02"]).replace(b"02/11/2026;GDAES", b"2026-11-02;GDAES"), "dd/mm/yyyy"),
        (csv_file(["2026-11-02"]).replace(f"{price('2026-11-02')};\r\n".encode(), b"n/a;\r\n", 1), "not a number"),
        (csv_file(["2026-11-02"], delivery_shift=2), "expected the next day"),
        (csv_file(["2026-11-02"]) + csv_file(["2026-11-02"]).split(b"\r\n", 2)[2], "twice"),
    ],
)
def test_malformed_csv_raises(content, match):
    with pytest.raises(FuelSourceError, match=match):
        mibgas.parse_csv(content)


def test_malformed_xlsx_raises():
    with pytest.raises(FuelSourceError, match="not an xlsx"):
        mibgas.parse_xlsx(b"<html>maintenance</html>")
    with pytest.raises(FuelSourceError, match="trading-data sheet"):
        mibgas.parse_xlsx(xlsx_file(["2016-01-01"], sheet="Prices"))
    with pytest.raises(FuelSourceError, match="columns"):
        mibgas.parse_xlsx(xlsx_file(["2016-01-01"], price_header="Close"))


# -- fetch --------------------------------------------------------------------------------------------------------


def test_fetch_reads_only_the_years_it_needs_xlsx_to_2021_then_csv(today):
    files = {
        (2021, "xlsx"): xlsx_file(pd.date_range("2021-01-01", "2021-12-31")),
        (2022, "csv"): csv_file(year_days(2022)),
    }
    http = FakeHttp(files)
    got = fetched(http, "2021-12-20", "2022-01-10")
    assert [url.rsplit("/", 1)[-1] for url, _ in http.calls] == ["MIBGAS_Data_2021.xlsx", "MIBGAS_Data_2022.csv"]
    window = got["2021-12-20":"2022-01-10"]
    assert len(window) == 22
    np.testing.assert_array_equal(window.to_numpy(), [price(d) for d in window.index])


def test_fetch_never_asks_for_a_future_year_or_one_before_the_market(today):
    http = FakeHttp({(2026, "csv"): csv_file(year_days(2026), empty_last=True)})
    got = fetched(http, "2026-10-01", "2027-03-01")
    assert [url.rsplit("/", 1)[-1] for url, _ in http.calls] == ["MIBGAS_Data_2026.csv"]
    assert got.index.max() == pd.Timestamp("2026-11-07")  # 08/11 has no price yet
    http = FakeHttp({(2015, "xlsx"): xlsx_file(pd.date_range("2015-12-16", "2015-12-31"), sheet="Trading Data")})
    got = fetched(http, "2014-06-01", "2015-12-31")
    assert len(http.calls) == 1 and got.index.min() == pd.Timestamp("2015-12-16")
    assert fetched(FakeHttp({}), "2014-01-01", "2015-12-15").empty


def test_a_trading_day_in_two_files_takes_its_own_years_value(today):
    old = csv_file(year_days(2022))
    newer = csv_file(year_days(2023)).replace(
        f"31/12/2022;GDAES_D+1;PVB;ES;01/01/2023;01/01/2023;{price('2022-12-31')};".encode(),
        b"31/12/2022;GDAES_D+1;PVB;ES;01/01/2023;01/01/2023;99.0;",
    )
    got = fetched(FakeHttp({(2022, "csv"): old, (2023, "csv"): newer}), "2022-12-01", "2023-01-31")
    assert got[pd.Timestamp("2022-12-31")] == price("2022-12-31")
    got = fetched(FakeHttp({(2023, "csv"): newer}), "2023-01-01", "2023-01-31")  # 2022 not read: the 2023 row is used
    assert got[pd.Timestamp("2022-12-31")] == 99.0


def test_the_new_years_file_may_be_missing_on_the_first_days_of_january(today, caplog):
    today("2027-01-01")
    http = FakeHttp({(2026, "csv"): csv_file(year_days(2026, today=pd.Timestamp("2026-12-31")))})
    with caplog.at_level(logging.WARNING):
        got = fetched(http, "2026-12-01", "2027-01-01")
    assert got.index.max() == pd.Timestamp("2026-12-31") and "not published yet" in caplog.text
    today("2027-01-10")
    with pytest.raises(FuelSourceError, match="404"):
        fetched(http, "2026-12-01", "2027-01-09")


def test_an_empty_answer_for_published_trading_days_raises(today):
    empty = csv_file([]).rstrip(b"\r\n")
    with pytest.raises(FuelSourceError, match="no GDAES_D"):
        fetched(FakeHttp({(2025, "csv"): empty}), "2025-03-01", "2025-03-31")


# -- release model ------------------------------------------------------------------------------------------------


def test_trading_day_is_known_from_midnight_madrid_on_the_next_day_also_across_the_autumn_switch():
    instants = SPEC.release.instants(pd.DatetimeIndex(["2024-07-10", "2024-10-26", "2024-10-27"]))
    assert list(instants) == [
        pd.Timestamp("2024-07-10 22:00", tz="UTC"),  # 00:00 CEST on 11/07
        pd.Timestamp("2024-10-26 22:00", tz="UTC"),  # 00:00 CEST on the 25-hour day
        pd.Timestamp("2024-10-27 23:00", tz="UTC"),  # 00:00 CET
    ]


def test_as_known_uses_trading_day_d_minus_1_whose_gas_flows_on_d():
    obs = pd.Series(
        {pd.Timestamp("2024-03-08"): 8.0, pd.Timestamp("2024-03-09"): 9.0, pd.Timestamp("2024-03-10"): 10.0}
    )
    days = pd.DatetimeIndex(["2024-03-09", "2024-03-10", "2024-03-11"])
    values, ages, _ = as_known(obs, SPEC, SPEC.release, days, "11:45", MADRID, SPEC.max_age)
    np.testing.assert_array_equal(values, [8.0, 9.0, 10.0])  # never today's session (labelled D)
    np.testing.assert_array_equal(ages, [1.0, 1.0, 1.0])
    midnight, _, _ = as_known(obs, SPEC, SPEC.release, days, "00:00", MADRID, SPEC.max_age)
    np.testing.assert_array_equal(midnight, [8.0, 9.0, 10.0])


def test_fuel_source_end_to_end_with_the_real_http_layer(today):
    today("2024-11-08")
    http = FakeHttp({(2024, "csv"): csv_file(year_days(2024, today=pd.Timestamp("2024-11-08")), empty_last=True)})
    source = FuelSource("mibgas_es", timezone=MADRID, freq="1h", issue_time="11:45")
    source.session = FakeSession(http)
    start = pd.Timestamp("2024-10-26", tz=MADRID).tz_convert("UTC")
    end = pd.Timestamp("2024-10-29", tz=MADRID).tz_convert("UTC")
    df = source.fetch(start, end)
    local = df.index.tz_convert(MADRID)
    assert len(df) == 24 + 25 + 24  # the autumn switch day has 25 hours
    expected = [price(pd.Timestamp(d) - pd.Timedelta(days=1)) for d in local.strftime("%Y-%m-%d")]
    np.testing.assert_array_equal(df["fuel_mibgas_es"].to_numpy(), expected)
    assert (df["fuel_mibgas_es_age"] == 1).all()


def test_series_is_in_the_catalogue():
    assert _fuel.CATALOGUE["mibgas_es"] is SPEC and _fuel.PROVIDERS["mibgas"] is mibgas.PROVIDER
    assert mibgas.PROVIDER.attribution == "MIBGAS (mibgas.es)"


# -- live ---------------------------------------------------------------------------------------------------------


@pytest.mark.integration
def test_live_recent_trading_days():
    http = Http(requests.Session(), logging.getLogger(__name__))
    today = pd.Timestamp.now(tz=MADRID).tz_localize(None).normalize()
    got = mibgas.PROVIDER.fetch(http, mibgas.SERIES, today - pd.Timedelta(days=14), today)["mibgas_es"]
    recent = got[today - pd.Timedelta(days=14) :]
    assert len(recent) >= 10
    assert got.index.max() <= today
    assert recent.between(1, 500).all()
