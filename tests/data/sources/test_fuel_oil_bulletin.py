"""FuelSource provider `oil_bulletin`: the bulletin page and history workbook in their real layout, synthetic numbers.

The workbook is built here with openpyxl like the Commission's file: a sheet per tax treatment, row 0 the column
codes, row 1 the product names, row 2 the units, then one row per price date (newest first, Mondays) and the notes
at the bottom."""

import datetime as dt
import io
import logging

import numpy as np
import openpyxl
import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources._fuel import oil_bulletin as ob
from epftoolbox2.data.sources._fuel._http import FuelSourceError, Http
from epftoolbox2.data.sources._fuel.spec import as_known
from epftoolbox2.data.sources.fuel import FuelSource

DIESEL, HEATING, FUEL_OIL = ob.SERIES
LINK = "/document/download/906e60ca-8b6a-44e7-8589-652854d2fd3f_en?filename=Weekly_Oil_Bulletin_Prices_History_maticni_4web.xlsx"
PAGE = f"""<html><body>
<a href="/document/download/264c2d0f-f161-4ea3-a777-78faae59bea0_en?filename=Weekly%20Oil%20Bulletin%20Weekly%20prices%20with%20Taxes%20-%202026-09-21.xlsx">Prices with taxes</a>
<a href="/document/download/ccdc6e96-6792-40cb-b0b4-b6609f1e30d0_en?filename=Oil_Bulletin_Duties_and_taxes.xlsx">Duties</a>
<p>Price developments 2005 onwards (xlsx)</p><a href="{LINK}" class="ecl-file__download">Download</a>
</body></html>"""
PRODUCTS = ["euro95", "diesel", "heating_oil", "fuel_oil_1", "fuel_oil_2", "LPG"]
UNITS = ["1000 l", "1000 l", "1000 l", "t", "t", "1000 l"]
MONDAYS = pd.date_range("2026-09-07", "2026-11-02", freq="7D")[::-1]  # newest first, as in the file


def workbook(dates=MONDAYS, units=UNITS, sheets=("Prices with taxes", "Prices wo taxes"), cells=None, codes=None):
    """Synthetic values: wo-tax diesel on the k-th oldest date is 1000 + k, heating 900 + k, fuel oil 1 500 + k;
    the with-tax sheet adds 700 so a wrong sheet is visible. `cells` overrides {(row, column): value}."""
    book = openpyxl.Workbook()
    book.remove(book.active)
    for sheet in sheets:
        tag = "wo_tax" if "wo" in sheet else "with_tax"
        add = 0.0 if tag == "wo_tax" else 700.0
        ws = book.create_sheet(sheet)
        title = "net of duties and taxes" if tag == "wo_tax" else "inclusive of duties and taxes"
        names = codes or [f"EU_price_{tag}_{p}" for p in PRODUCTS] + [f"EUR_price_{tag}_{p}" for p in PRODUCTS]
        half = len(names) // 2
        ws.append([f"Consumer prices of petroleum products {title}", "CTR", *names[:half], "CTR", *names[half:]])
        ws.append(
            [None, None, "Euro-super 95  (I)", "Gas oil automobile", " Gas oil de chauffage", " Fuel oil", "", "GPL"]
        )
        ws.append(["Date", None, *units, None, *units])
        n = len(dates)
        for i, day in enumerate(dates):
            k = n - 1 - i
            row = [1100 + k, 1000 + k, 900 + k, 500 + k, 480 + k, 600 + k]
            ws.append([day.to_pydatetime(), "EU_", *[v + add for v in row], "EUR_", *[v + add + 5 for v in row]])
        ws.append([None, None])
        ws.append(["Notes:", None])
        ws.append([None, "(I)", "At the pump"])
        ws.append([None, "The prices communicated by the Member States are ... Reproduction is authorised."])
        for (r, c), value in (cells or {}).items():
            ws.cell(row=r + 1, column=c + 1).value = value  # cell(value=None) would not clear it
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, content=b"", status=200):
        self.status_code = status
        self.reason = "OK" if status == 200 else "Not Found"
        self.headers = {}
        self.content = content
        self.text = content.decode("utf-8", errors="replace")


class FakeSession:
    def __init__(self, page=PAGE, xlsx=None):
        self.page = page
        self.xlsx = workbook() if xlsx is None else xlsx
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None, **kwargs):
        self.calls.append(url)
        if url == ob.PAGE_URL:
            return FakeResponse(self.page.encode())
        if url == ob.BASE_URL + LINK:
            return FakeResponse(self.xlsx)
        return FakeResponse(status=404)


def fetch(session):
    http = Http(session, logging.getLogger("test_fuel_oil_bulletin"), sleep=lambda s: None)
    return ob.PROVIDER.fetch(http, ob.SERIES, pd.Timestamp("2026-09-01"), pd.Timestamp("2026-11-08"))


# -- parsing ----------------------------------------------------------------------------------------------------------


def test_fetch_finds_the_link_and_reads_the_net_of_tax_eu_columns():
    session = FakeSession()
    got = fetch(session)
    assert session.calls == [ob.PAGE_URL, ob.BASE_URL + LINK]
    diesel = got["oil_bulletin_diesel"]
    assert list(diesel.index) == list(MONDAYS[::-1])  # sorted, labelled with the price date (Mondays)
    assert diesel.index.tz is None and set(diesel.index.weekday) == {0}
    assert diesel.iloc[0] == 1000.0 and diesel.iloc[-1] == 1000.0 + len(MONDAYS) - 1  # not the with-tax 1700
    assert got["oil_bulletin_heating_oil"].iloc[0] == 900.0
    assert got["oil_bulletin_fuel_oil"].iloc[0] == 500.0  # fuel_oil_1 (low sulphur), not fuel_oil_2 (480)


def test_an_empty_cell_is_not_an_observation():
    # row 3 is the newest date; blank its diesel cell (column D)
    got = ob.parse_history(workbook(cells={(3, 3): None}), [DIESEL, HEATING])
    assert MONDAYS[0] not in got["oil_bulletin_diesel"].index
    assert MONDAYS[0] in got["oil_bulletin_heating_oil"].index


def test_absolute_link_is_kept():
    page = PAGE.replace(f'href="{LINK}"', f'href="https://energy.ec.europa.eu{LINK}"')
    assert ob.find_history_link(page) == ob.BASE_URL + LINK


@pytest.mark.parametrize(
    "page, message",
    [
        (PAGE.replace("Prices_History_maticni_4web", "Prices_History_new"), "no link"),
        (PAGE + f'<a href="{LINK.replace("906e60ca", "aaaaaaaa")}">x</a>', "2 different links"),
    ],
)
def test_missing_or_ambiguous_link_raises(page, message):
    with pytest.raises(FuelSourceError, match=message):
        ob.find_history_link(page)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"sheets": ("Prices with taxes",)}, "no sheet 'Prices wo taxes'"),
        ({"codes": [f"EU_price_wo_tax_x{i}" for i in range(12)]}, "column 'EU_price_wo_tax_diesel' found 0 times"),
        ({"units": ["1000 l"] * 6}, "per '1000 l', expected 't'"),
        ({"cells": {(4, 3): "1,007.5"}}, "non-numeric EU_price_wo_tax_diesel"),  # "n/a" etc. read as missing
        ({"dates": MONDAYS.insert(1, MONDAYS[1])}, "appear twice"),
        ({"dates": pd.DatetimeIndex([])}, "no dated rows"),
    ],
)
def test_malformed_workbooks_raise(kwargs, message):
    with pytest.raises(FuelSourceError, match=message):
        ob.parse_history(workbook(**kwargs), ob.SERIES)


def test_a_header_without_eu_codes_raises():
    with pytest.raises(FuelSourceError, match="no 'EU_price_wo_tax_\\*' header"):
        ob.parse_history(workbook(codes=[f"XX_{i}" for i in range(12)]), ob.SERIES)


def test_a_download_that_is_not_xlsx_raises():
    with pytest.raises(FuelSourceError, match="did not return an xlsx"):
        fetch(FakeSession(xlsx=b"<html>maintenance</html>"))
    with pytest.raises(FuelSourceError, match="not a readable xlsx"):
        ob.parse_history(b"PK\x03\x04broken", ob.SERIES)


def test_a_failed_download_raises():
    with pytest.raises(FuelSourceError, match="HTTP 404"):
        fetch(FakeSession(page=PAGE.replace("906e60ca", "bbbbbbbb")))


def test_catalogue_entries():
    for spec in ob.SERIES:
        assert _fuel.CATALOGUE[spec.id] is spec and spec.vintage == "latest_revision" and spec.max_age == 28
        assert spec.release.describe() == "day X known 00:00 Europe/Brussels on X+4"
    assert [s.unit for s in ob.SERIES] == ["EUR/1000 l", "EUR/1000 l", "EUR/t"]
    assert "European Commission, Weekly Oil Bulletin" in ob.PROVIDER.attribution


# -- release model --------------------------------------------------------------------------------------------------


def test_price_date_is_known_from_friday_00_00_brussels():
    obs = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-10-26", "2026-11-02"]))  # Mondays
    days = pd.DatetimeIndex(["2026-11-05", "2026-11-06", "2026-11-12", "2026-11-13"])  # Thu, Fri, Thu, Fri
    values, ages, _ = as_known(obs, DIESEL, DIESEL.release, days, "11:45", "Europe/Brussels", 28)
    np.testing.assert_array_equal(values, [1.0, 2.0, 2.0, 2.0])
    np.testing.assert_array_equal(ages, [10.0, 4.0, 10.0, 11.0])
    # a market whose 00:00 is before Brussels' midnight (Lisbon 00:00 = 01:00 Brussels) sees it at 00:00 too,
    # one east of Brussels (Helsinki 00:30 = 23:30 Brussels on Thursday) does not
    lisbon, _, _ = as_known(obs, DIESEL, DIESEL.release, days[1:2], "00:00", "Europe/Lisbon", 28)
    helsinki, _, _ = as_known(obs, DIESEL, DIESEL.release, days[1:2], "00:30", "Europe/Helsinki", 28)
    assert lisbon[0] == 2.0 and helsinki[0] == 1.0


def test_old_christmas_gap_stays_within_the_staleness_limit():
    # before 2022: price dates 2020-12-21 then 2021-01-11, the second known 2021-01-15
    obs = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2020-12-21", "2021-01-11"]))
    days = pd.date_range("2021-01-10", "2021-01-15", freq="D")
    values, ages, stale = as_known(obs, DIESEL, DIESEL.release, days, "11:45", "Europe/Brussels", DIESEL.max_age)
    assert len(stale) == 0 and ages.max() == 24.0
    np.testing.assert_array_equal(values, [1.0] * 5 + [2.0])


def test_fuel_source_end_to_end(monkeypatch):
    source = FuelSource(["oil_bulletin_diesel", "oil_bulletin_fuel_oil"], timezone="Europe/Warsaw", freq="1D")
    monkeypatch.setattr(source, "session", FakeSession())
    start = pd.Timestamp("2026-11-04", tz="Europe/Warsaw").tz_convert("UTC")
    end = pd.Timestamp("2026-11-08", tz="Europe/Warsaw").tz_convert("UTC")
    df = source.fetch(start, end)
    local = list(df.index.tz_convert("Europe/Warsaw").strftime("%Y-%m-%d"))
    newest = 1000.0 + len(MONDAYS) - 1  # price date 2026-11-02
    assert dict(zip(local, df["fuel_oil_bulletin_diesel"])) == {
        "2026-11-04": newest - 1,
        "2026-11-05": newest - 1,
        "2026-11-06": newest,
        "2026-11-07": newest,
    }
    assert list(df["fuel_oil_bulletin_diesel_age"]) == [9.0, 10.0, 4.0, 5.0]


# -- live -----------------------------------------------------------------------------------------------------------


@pytest.mark.integration
def test_live_oil_bulletin():
    import requests

    http = Http(requests.Session(), logging.getLogger("test_fuel_oil_bulletin"))
    today = pd.Timestamp(dt.date.today())
    got = ob.PROVIDER.fetch(http, ob.SERIES, today - pd.Timedelta(days=60), today)
    for spec in ob.SERIES:
        values = got[spec.id]
        recent = values[values.index >= today - pd.Timedelta(days=60)]
        assert len(recent) >= 6, spec.id
        assert values.index.max() <= today and set(recent.index.weekday) == {0}
        assert recent.between(100, 5000).all(), spec.id
    assert got["oil_bulletin_diesel"].index.min() == pd.Timestamp("2005-01-03")
