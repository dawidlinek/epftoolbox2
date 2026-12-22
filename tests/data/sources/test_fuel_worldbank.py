"""World Bank Pink Sheet provider: workbook parsing, link discovery, release model. Offline, synthetic numbers."""

import io

import numpy as np
import openpyxl
import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources import fuel as fuel_module
from epftoolbox2.data.sources._fuel import FuelSourceError
from epftoolbox2.data.sources._fuel.spec import as_known
from epftoolbox2.data.sources._fuel.worldbank import PROVIDER, find_workbook_url, parse_workbook
from epftoolbox2.data.sources.fuel import FuelSource

IDS = ["wb_coal_au", "wb_coal_za", "wb_gas_eu", "wb_brent"]
HEADERS = [
    "Crude oil, average",
    "Crude oil, Brent",
    "Coal, Australian",
    "Coal, South African **",
    "Natural gas, Europe",
]
UNITS = ["($/bbl)", "($/bbl)", "($/mt)", "($/mt)", "($/mmbtu)"]
PAGE = (
    '<a href="https://thedocs.worldbank.org/en/doc/abc123-0050012026/related/CMO-Pink-Sheet-November-2026.pdf">pdf</a>'
    '<a href="https://thedocs.worldbank.org/en/doc/abc123-0050012026/related/CMO-Historical-Data-Monthly.xlsx">x</a>'
)


def workbook(months=6, units=UNITS, headers=HEADERS, header_row=4, blank_first="…", bad=None):
    wb = openpyxl.Workbook()
    wb.active.title = "Mismatch Details"
    ws = wb.create_sheet("Monthly Prices")
    ws.cell(1, 1, "World Bank Commodity Price Data (The Pink Sheet)")
    ws.cell(4, 1, "Updated on November 03, 2026")
    for j, (h, u) in enumerate(zip(headers, units), start=2):
        ws.cell(header_row + 1, j, h)
        ws.cell(header_row + 2, j, u)
    for i in range(months):
        row = header_row + 3 + i
        ws.cell(row, 1, f"{2026 - (months - 1 - i) // 12}M{(i % 12) + 1:02d}")
        for j in range(len(headers)):
            ws.cell(row, 2 + j, blank_first if (i == 0 and j == 2) else 10.0 * (j + 1) + i)
    if bad:
        ws.cell(header_row + 3, 3, bad)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


class Resp:
    def __init__(self, content=b"", text=""):
        self.content, self.text = content, text


class FakeHttp:
    def __init__(self, xlsx, page=PAGE):
        self.xlsx, self.page, self.calls = xlsx, page, []

    def get(self, url, label, params=None, headers=None, ca_bundle=None, timeout=None):
        self.calls.append(url)
        if url.endswith(".xlsx"):
            return Resp(content=self.xlsx)
        return Resp(text=self.page)


def spec(sid):
    return _fuel.CATALOGUE[sid]


def test_parsing_labels_months_by_first_day_matches_headers_and_units():
    got = PROVIDER.fetch(
        FakeHttp(workbook()), [spec(i) for i in IDS], pd.Timestamp("2026-01-01"), pd.Timestamp("2026-06-30")
    )
    brent = got["wb_brent"]
    assert list(brent.index) == list(pd.date_range("2026-01-01", periods=6, freq="MS"))
    assert brent.iloc[0] == 20.0 and brent.iloc[5] == 25.0  # column "Crude oil, Brent"
    assert got["wb_coal_za"].iloc[0] == 40.0  # header "Coal, South African **" matched without the asterisks
    assert got["wb_gas_eu"].iloc[2] == 52.0
    assert got["wb_brent"].dtype == float


def test_placeholder_cells_are_missing_not_zero():
    got = PROVIDER.fetch(
        FakeHttp(workbook()), [spec("wb_coal_au")], pd.Timestamp("2026-01-01"), pd.Timestamp("2026-06-30")
    )
    assert pd.Timestamp("2026-01-01") not in got["wb_coal_au"].index
    assert got["wb_coal_au"].iloc[0] == 31.0


def test_one_download_of_the_page_and_the_file_per_fetch():
    http = FakeHttp(workbook())
    PROVIDER.fetch(http, [spec(i) for i in IDS], pd.Timestamp("2026-01-01"), pd.Timestamp("2026-06-30"))
    assert http.calls == [
        "https://www.worldbank.org/en/research/commodity-markets",
        "https://thedocs.worldbank.org/en/doc/abc123-0050012026/related/CMO-Historical-Data-Monthly.xlsx",
    ]


def test_link_discovery_and_missing_link():
    assert find_workbook_url(PAGE).endswith("/abc123-0050012026/related/CMO-Historical-Data-Monthly.xlsx")
    assert find_workbook_url('<a href="/en/doc/x/related/CMO-Historical-Data-Monthly.xlsx">').startswith(
        "https://www.worldbank.org/en/doc/"
    )
    with pytest.raises(FuelSourceError, match="no link"):
        find_workbook_url("<a href='CMO-Pink-Sheet.pdf'>")
    with pytest.raises(FuelSourceError, match="no link"):
        PROVIDER.fetch(
            FakeHttp(workbook(), page="<html></html>"),
            [spec("wb_brent")],
            pd.Timestamp("2026-01-01"),
            pd.Timestamp("2026-02-01"),
        )


def test_wrong_unit_missing_column_missing_sheet_and_text_cell_raise():
    with pytest.raises(FuelSourceError, match="unit"):
        parse_workbook(workbook(units=["($/bbl)", "($/bbl)", "($/kg)", "($/mt)", "($/mmbtu)"]), ["Coal, Australian"])
    with pytest.raises(FuelSourceError, match="not found"):
        parse_workbook(
            workbook(headers=["Crude oil, average", "Crude oil, Brent", "Coal, Colombian", "x", "y"]),
            ["Coal, Australian"],
        )
    with pytest.raises(FuelSourceError, match="Monthly Prices"):
        wb = openpyxl.Workbook()
        buf = io.BytesIO()
        wb.save(buf)
        parse_workbook(buf.getvalue(), ["Crude oil, Brent"])
    with pytest.raises(FuelSourceError, match="non-numeric"):
        parse_workbook(workbook(bad="see note"), ["Crude oil, Brent"])
    with pytest.raises(FuelSourceError):
        parse_workbook(b"not a workbook", ["Crude oil, Brent"])


def test_header_row_position_may_move():
    got = parse_workbook(workbook(header_row=6), ["Crude oil, Brent"])
    assert len(got["Crude oil, Brent"]) == 6


def test_release_is_the_tenth_of_the_next_month_at_midnight_utc():
    obs = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-08-01", "2026-09-01"]))
    s = spec("wb_brent")
    days = pd.DatetimeIndex(["2026-10-09", "2026-10-10", "2026-11-09", "2026-11-10"])
    values, ages, _ = as_known(obs, s, s.release, days, "11:45", "UTC", s.max_age)
    np.testing.assert_array_equal(values, [1.0, 2.0, 2.0, 2.0])  # October is not in the file
    assert ages[0] == 39 and ages[1] == 10


def test_end_to_end_through_fuelsource(monkeypatch):
    monkeypatch.setattr(fuel_module, "Http", lambda session, logger: FakeHttp(workbook(months=12)))
    df = FuelSource("wb_brent", timezone="UTC", freq="1D", issue_time="11:45").fetch(
        pd.Timestamp("2026-02-09", tz="UTC"), pd.Timestamp("2026-02-12", tz="UTC")
    )
    # The file starts in January 2026, released on the 10th of February: not known on the 9th.
    assert np.isnan(df["fuel_wb_brent"].iloc[0])
    assert df["fuel_wb_brent"].iloc[1:].tolist() == [20.0, 20.0]
    assert df["fuel_wb_brent_age"].iloc[1:].tolist() == [10, 11]


def test_catalogue_entries():
    for sid in IDS:
        s = spec(sid)
        assert s.period == "month" and s.vintage == "latest_revision" and s.max_age == 75
        assert s.release.day_of_month == 10 and s.release.months_after == 1 and s.release.zone == "UTC"
    assert "CC BY" in PROVIDER.attribution


@pytest.mark.integration
def test_live_pink_sheet():
    import logging

    import requests

    from epftoolbox2.data.sources._fuel import Http

    http = Http(requests.Session(), logging.getLogger("test"))
    got = PROVIDER.fetch(http, [spec(i) for i in IDS], pd.Timestamp("2025-01-01"), pd.Timestamp.now().normalize())
    today = pd.Timestamp.now().normalize()
    for sid, series in got.items():
        assert len(series) >= 12 and series.index[-1] <= today
        assert series.iloc[-12:].between(1, 1000).all(), sid
