"""FuelSource provider: World Bank Commodity Price Data (the Pink Sheet), monthly averages in nominal USD.

One workbook, `CMO-Historical-Data-Monthly.xlsx`, sheet "Monthly Prices": a title block, a header row of series names,
a units row, then one row per month labelled like "1960M01" (empty cells are the placeholder "…"). The workbook's URL
carries a hash that changes with every edition, so it is read from the commodity-markets page each time.
"""

from __future__ import annotations

import io
import re
from typing import Dict, List, Sequence

import pandas as pd

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

PAGE_URL = "https://www.worldbank.org/en/research/commodity-markets"
SHEET = "Monthly Prices"
_LINK = re.compile(r"""href=["']([^"']*CMO-Historical-Data-Monthly\.xlsx)["']""", re.IGNORECASE)
_MONTH = re.compile(r"(\d{4})M(\d{2})")
_PLACEHOLDERS = {"", "…", "...", "..", "-", "–", "x", "n/a", "na"}
# Units row text (lower case, no brackets) the provider expects for each series key.
_UNITS = {
    "Coal, Australian": "$/mt",
    "Coal, South African": "$/mt",
    "Natural gas, Europe": "$/mmbtu",
    "Crude oil, Brent": "$/bbl",
}
_HEADER_SEARCH_ROWS = 20


def find_workbook_url(page_html: str) -> str:
    """The URL of the monthly workbook on the commodity-markets page; a clear error if the page has no such link."""
    match = _LINK.search(page_html)
    if not match:
        raise FuelSourceError(
            f"World Bank: no link to CMO-Historical-Data-Monthly.xlsx found on {PAGE_URL}; the page layout may have "
            "changed"
        )
    url = match.group(1)
    if url.startswith("//"):
        url = "https:" + url
    elif url.startswith("/"):
        url = "https://www.worldbank.org" + url
    return url


def _clean_name(value: object) -> str:
    return re.sub(r"[\s*]+$", "", str(value)).strip()


def _clean_unit(value: object) -> str:
    return re.sub(r"[()\s]", "", str(value)).lower()


def parse_workbook(content: bytes, keys: Sequence[str]) -> Dict[str, pd.Series]:
    """Monthly series for each header in `keys`, labelled with the first day of the month."""
    try:
        sheet = pd.read_excel(io.BytesIO(content), sheet_name=SHEET, header=None, dtype=object)
    except Exception as exc:  # noqa: BLE001 - bad workbook, missing sheet, ...
        raise FuelSourceError(f"World Bank: cannot read sheet {SHEET!r} of the workbook: {exc}") from exc
    header_row = None
    for row in range(min(_HEADER_SEARCH_ROWS, len(sheet))):
        names = {_clean_name(v) for v in sheet.iloc[row].tolist() if isinstance(v, str)}
        if "Crude oil, Brent" in names:
            header_row = row
            break
    if header_row is None or header_row + 1 >= len(sheet):
        raise FuelSourceError(f"World Bank: no header row (with 'Crude oil, Brent') in the first rows of {SHEET!r}")
    columns = {_clean_name(v): i for i, v in enumerate(sheet.iloc[header_row].tolist()) if isinstance(v, str)}
    units = sheet.iloc[header_row + 1]
    body = sheet.iloc[header_row + 2 :]
    labels = body.iloc[:, 0].astype(str).str.strip()
    is_month = labels.str.fullmatch(_MONTH.pattern)
    if not is_month.any():
        raise FuelSourceError(f"World Bank: no month rows like '1960M01' below the header of {SHEET!r}")
    periods = pd.to_datetime(labels[is_month].str.replace("M", "-", regex=False) + "-01", format="%Y-%m-%d")
    out: Dict[str, pd.Series] = {}
    for key in keys:
        if key not in columns:
            raise FuelSourceError(f"World Bank: column {key!r} not found in {SHEET!r}. Columns: {sorted(columns)[:40]}")
        col = columns[key]
        expected = _UNITS.get(key)
        got = _clean_unit(units.iloc[col])
        if expected is not None and got != expected:
            raise FuelSourceError(f"World Bank: column {key!r} has unit {units.iloc[col]!r}, expected '({expected})'")
        raw = body.loc[is_month, :].iloc[:, col]
        values = []
        for cell in raw.tolist():
            if isinstance(cell, str) and cell.strip().lower() in _PLACEHOLDERS or cell is None or pd.isna(cell):
                values.append(float("nan"))
                continue
            try:
                values.append(float(cell))
            except (TypeError, ValueError):
                raise FuelSourceError(f"World Bank: column {key!r} holds a non-numeric value {cell!r}") from None
        out[key] = pd.Series(values, index=pd.DatetimeIndex(periods.to_numpy()), dtype=float).dropna()
    return out


class WorldBankProvider(Provider):
    name = "worldbank"
    attribution = "World Bank Commodity Price Data (The Pink Sheet), CC BY 4.0"

    def fetch(self, http, series: Sequence[FuelSeries], since, until) -> Dict[str, pd.Series]:
        page = http.get(PAGE_URL, "World Bank commodity-markets page")
        url = find_workbook_url(page.text)
        workbook = http.get(url, "World Bank Pink Sheet monthly workbook")
        parsed = parse_workbook(workbook.content, sorted({s.key for s in series}))
        return {s.id: parsed[s.key] for s in series}


PROVIDER = WorldBankProvider()

_RELEASE = Release(
    "monthly",
    months_after=1,
    day_of_month=10,
    time="00:00",
    zone="UTC",
    note=(
        "Pink Sheet is released on the 2nd business day of M+1: the workbook of 2026-11-03 19:30 GMT (Last-Modified, "
        "measured 2026-11-08) already holds October 2026, the one of 2026-10-02 held September. Day 10 is a "
        "conservative margin over that."
    ),
)


def _series(sid: str, key: str, unit: str, description: str, history: str = "1960-01-01") -> FuelSeries:
    return FuelSeries(
        id=sid,
        provider="worldbank",
        key=key,
        unit=unit,
        period="month",
        release=_RELEASE,
        max_age=75,
        vintage="latest_revision",
        description=description,
        history=history,
    )


SERIES: List[FuelSeries] = [
    _series(
        "wb_coal_au",
        "Coal, Australian",
        "USD/t",
        "World Bank Pink Sheet: Australian thermal coal, monthly average",
        "1970-01-01",
    ),
    _series(
        "wb_coal_za",
        "Coal, South African",
        "USD/t",
        "World Bank Pink Sheet: South African thermal coal, monthly average",
        "1984-01-01",
    ),
    _series(
        "wb_gas_eu", "Natural gas, Europe", "USD/MMBtu", "World Bank Pink Sheet: European natural gas, monthly average"
    ),
    _series("wb_brent", "Crude oil, Brent", "USD/bbl", "World Bank Pink Sheet: Brent crude oil, monthly average"),
]
