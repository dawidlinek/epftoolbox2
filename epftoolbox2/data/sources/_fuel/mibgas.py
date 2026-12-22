"""FuelSource provider: MIBGAS, the Iberian gas market (Spanish virtual balancing point PVB).

`mibgas_es` is the MIBGAS daily price of the day-ahead product `GDAES_D+1` (EUR/MWh): the Last Price of the
trading session ("MIBGAS daily prices" page: last-price methodology, data updated at 18:00). It is labelled with the
TRADING day T; the product delivers gas on T+1. MIBGAS trades every calendar day.

Files, one per year Y, at `https://www.mibgas.es/en/file-access/MIBGAS_Data_{Y}.{ext}?path=AGNO_{Y}/XLS`:
- `.csv` (2021 on): a "Fecha Emisión :dd/mm/yyyy - HH:MM;" line, then `;`-separated rows `Trading day;Product;Place
  of delivery;Area;First Day Delivery;Last Day Delivery;"MIBGAS Daily Price [EUR/MWh]";` with dd/mm/yyyy dates.
  A file holds the 366 trading days up to its generation (the current year's file reaches back into the previous
  year), the newest row of the current year may have an empty price, and the 2021 file has no prices for
  31/12/2020 to 31/01/2021.
- `.xlsx` (2015 on): sheet "Trading Data" (to 2017) or "Trading Data PVB..." (2018 on), whose "Last Daily Price" /
  "Last Price" column equals the CSV price wherever both have one (checked for 2021-2026 on 2026-11-08; one
  exception, 16/07/2023: CSV 40.0, xlsx 27.01).
Years up to 2021 are read from the xlsx (it has January 2021), later years from the CSV. A trading day in two files
takes the value of its own year's file.
"""

from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from epftoolbox2._clock import settled_now

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

URL = "https://www.mibgas.es/en/file-access/MIBGAS_Data_{year}.{ext}"
ZONE = "Europe/Madrid"
FIRST_TRADING_DAY = pd.Timestamp("2015-12-16")
LAST_XLSX_YEAR = 2021  # from 2022 on the (much smaller) CSV is read
PRODUCT = "GDAES_D+1"
AREA = "ES"
CSV_PRICE_PREFIX = "MIBGAS Daily Price"
XLSX_PRICE_PREFIXES = ("Last Daily Price", "Last Price")
TIMEOUT = 120


def _today_madrid() -> pd.Timestamp:
    return settled_now().tz_convert(ZONE).tz_localize(None).normalize()


def _parse_number(value: Any, where: str) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if not text:
        return np.nan
    try:
        return float(text)
    except ValueError:
        raise FuelSourceError(f"MIBGAS: {where}: price is not a number: {text!r}") from None


def _parse_day(value: Any, where: str) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp) or hasattr(value, "year"):
        stamp = pd.Timestamp(value)
        if stamp != stamp.normalize():
            raise FuelSourceError(f"MIBGAS: {where}: date with a time of day: {value!r}")
        return stamp
    text = "" if value is None else str(value).strip()
    try:
        return pd.Timestamp(pd.to_datetime(text, format="%d/%m/%Y"))
    except (ValueError, TypeError):
        raise FuelSourceError(f"MIBGAS: {where}: unexpected date {text!r}, expected dd/mm/yyyy") from None


def _select(rows: List[Dict[str, Any]], price: str, label: str) -> pd.Series:
    """The GDAES_D+1 / ES rows as a series by trading day; checks that each delivers on the next day."""
    days: List[pd.Timestamp] = []
    values: List[float] = []
    for row in rows:
        if str(row.get("Product") or "").strip() != PRODUCT or str(row.get("Area") or "").strip() != AREA:
            continue
        day = _parse_day(row.get("Trading day"), label)
        delivery = _parse_day(row.get("First Day Delivery"), label)
        if delivery != day + pd.Timedelta(days=1):
            raise FuelSourceError(
                f"MIBGAS: {label}: {PRODUCT} traded {day:%Y-%m-%d} delivers {delivery:%Y-%m-%d}, expected the next day"
            )
        days.append(day)
        values.append(_parse_number(row.get(price), f"{label} {day:%Y-%m-%d}"))
    out = pd.Series(values, index=pd.DatetimeIndex(days), dtype=float)
    if out.index.has_duplicates:
        duplicated = out.index[out.index.duplicated()].unique()[:5]
        raise FuelSourceError(f"MIBGAS: {label}: trading days listed twice: {list(duplicated.strftime('%Y-%m-%d'))}")
    return out.sort_index()


def parse_csv(content: bytes, label: str = "MIBGAS csv") -> pd.Series:
    """GDAES_D+1 daily prices of a yearly CSV, by trading day (an empty price is NaN)."""
    text = content.decode("utf-8-sig") if isinstance(content, (bytes, bytearray)) else str(content)
    lines = text.splitlines()
    header_at = next((i for i, line in enumerate(lines[:5]) if line.startswith("Trading day;")), None)
    if header_at is None:
        raise FuelSourceError(f"MIBGAS: {label}: no 'Trading day;...' header in the first lines: {lines[:2]!r}")
    header = [h.strip().strip('"') for h in lines[header_at].split(";")]
    price = next((h for h in header if h.startswith(CSV_PRICE_PREFIX)), None)
    missing = [c for c in ("Trading day", "Product", "Area", "First Day Delivery") if c not in header]
    if price is None or missing:
        raise FuelSourceError(f"MIBGAS: {label}: unexpected columns {header}")
    rows = []
    for line in lines[header_at + 1 :]:
        if not line.strip():
            continue
        cells = [c.strip().strip('"') for c in line.split(";")]
        rows.append(dict(zip(header, cells)))
    return _select(rows, price, label)


def parse_xlsx(content: bytes, label: str = "MIBGAS xlsx") -> pd.Series:
    """GDAES_D+1 last daily prices of a yearly workbook, by trading day (no trade: NaN)."""
    import openpyxl

    if not bytes(content[:2]) == b"PK":
        raise FuelSourceError(f"MIBGAS: {label}: not an xlsx file: {bytes(content[:60])!r}")
    try:
        book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001 - any unreadable workbook
        raise FuelSourceError(f"MIBGAS: {label}: unreadable workbook ({exc})") from None
    try:
        names = [n for n in book.sheetnames if n == "Trading Data" or n.startswith("Trading Data PVB")]
        if len(names) != 1:
            raise FuelSourceError(f"MIBGAS: {label}: no single PVB trading-data sheet in {book.sheetnames}")
        sheet = book[names[0]].iter_rows(values_only=True)
        first = next(sheet, None) or ()
        header = [re.sub(r"\s+", " ", str(h)).strip() if h is not None else "" for h in first]
        price = next((h for h in header if h.startswith(XLSX_PRICE_PREFIXES)), None)
        missing = [c for c in ("Trading day", "Product", "Area", "First Day Delivery") if c not in header]
        if price is None or missing:
            raise FuelSourceError(f"MIBGAS: {label}: unexpected columns {header[:12]} in sheet {names[0]!r}")
        rows = [dict(zip(header, row)) for row in sheet if any(v is not None for v in row)]
    finally:
        book.close()
    return _select(rows, price, label)


class MibgasProvider(Provider):
    name = "mibgas"
    attribution = "MIBGAS (mibgas.es)"

    def _year(self, http, year: int) -> Optional[pd.Series]:
        ext = "xlsx" if year <= LAST_XLSX_YEAR else "csv"
        label = f"MIBGAS {year} {ext}"
        url = URL.format(year=year, ext=ext)
        today = _today_madrid()
        try:
            response = http.get(url, label, params={"path": f"AGNO_{year}/XLS"}, timeout=TIMEOUT)
        except FuelSourceError as exc:
            # In the first days of January the new year's file may not exist yet; the previous one covers it.
            if year == today.year and today.dayofyear <= 3 and "404" in str(exc):
                logger = getattr(http, "logger", None)
                if logger is not None:
                    logger.warning(f"FuelSource: {label} not published yet; using the files up to {year - 1}")
                return None
            raise
        content = response.content
        return parse_xlsx(content, label) if ext == "xlsx" else parse_csv(content, label)

    def fetch(
        self, http, series: Sequence[FuelSeries], since: pd.Timestamp, until: pd.Timestamp
    ) -> Dict[str, pd.Series]:
        since = pd.Timestamp(since).normalize()
        until = pd.Timestamp(until).normalize()
        if until < since:
            raise ValueError(f"MIBGAS: until {until:%Y-%m-%d} is before since {since:%Y-%m-%d}")
        today = _today_madrid()
        first, last = max(since, FIRST_TRADING_DAY), min(until, today)
        merged = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        for year in range(first.year, last.year + 1) if first <= last else ():
            values = self._year(http, year)
            if values is None:
                continue
            own = values[values.index.year == year]
            other = values[(values.index.year != year) & ~values.index.isin(merged.index)]
            merged = pd.concat([merged[~merged.index.isin(own.index)], own, other]).sort_index()
        merged = merged.dropna()
        # Trading days up to two days ago are always published; a range that holds one must not come back empty.
        if merged.empty and first <= min(until, today - pd.Timedelta(days=2)):
            raise FuelSourceError(f"MIBGAS: no {PRODUCT} prices for trading days {first:%Y-%m-%d}..{last:%Y-%m-%d}")
        return {spec.id: merged.copy() for spec in series}


PROVIDER = MibgasProvider()

SERIES: List[FuelSeries] = [
    FuelSeries(
        id="mibgas_es",
        provider="mibgas",
        key=PRODUCT,
        unit="EUR/MWh",
        period="day",
        release=Release(
            "after_day",
            days_after=1,
            time="00:00",
            zone=ZONE,
            note=(
                "mibgas.es 'MIBGAS daily prices' page (2026-11-08): last price per trading session, data updated at "
                "18:00; session ends 23:00 at the latest (Instruction 2026/HORNEG_01, from 2026-06-16). Yearly CSVs "
                "are stamped 31/12 21:33-21:39 with 31/12 priced; the 2026 file stamped 08/11 09:32 had 07/11 priced "
                "and 08/11 empty. So trading day T is known by 00:00 Madrid on T+1; first-seen times unmeasured"
            ),
        ),
        max_age=10,
        vintage="latest_revision",
        description=(
            "MIBGAS daily (last) price of the day-ahead product GDAES_D+1 at the Spanish PVB, EUR/MWh, labelled with "
            "the trading day T (delivery T+1); D uses T <= D-1, whose gas is delivered on D itself"
        ),
        history="2015-12-16",
        extra={"product": PRODUCT, "area": AREA, "place_of_delivery": "PVB"},
    )
]
