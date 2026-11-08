"""FuelSource provider: the European Commission's Weekly Oil Bulletin, price history since 2005.

The history workbook `Weekly_Oil_Bulletin_Prices_History_maticni_4web.xlsx` is linked from the bulletin page behind
a `/document/download/<uuid>_en?filename=...` URL whose uuid changes, so the page is read first to find it. Each
row is one price date (a Monday: the prices "as of" that day, submitted by the Member States on Wednesday, mailed
to subscribers and posted on Thursday). The series read the sheet "Prices wo taxes" (net of duties and taxes), the
EU-27 weighted average (`EU_price_wo_tax_*` columns, in EUR), because excise duties and VAT change by decree and
would show up as level jumps that are not market moves. The sheet "Prices with taxes" has the same layout.
"""

from __future__ import annotations

import datetime
import io
import re
from typing import Any, Dict, List, Sequence

import pandas as pd

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

PAGE_URL = "https://energy.ec.europa.eu/data-and-analysis/weekly-oil-bulletin_en"
BASE_URL = "https://energy.ec.europa.eu"
FILE_NAME = "Weekly_Oil_Bulletin_Prices_History_maticni_4web.xlsx"
SHEET = "Prices wo taxes"
_LINK = re.compile(
    r"""href=["']((?:https://energy\.ec\.europa\.eu)?/document/download/[0-9a-fA-F-]+_en\?filename="""
    + re.escape(FILE_NAME)
    + r""")["']"""
)

_RELEASE = Release(
    "after_day",
    days_after=4,
    time="00:00",
    zone="Europe/Brussels",
    note=(
        "Conservative: price date X (a Monday) known 00:00 Europe/Brussels on X+4 (Friday). The page (read "
        "2026-11-08) says data are submitted on Wednesdays and the bulletin is mailed every Thursday; its history "
        "workbook dated 5 November 2026 ended with the price date 2026-11-02. In 98 Wayback captures of the page "
        "(2024-03 to 2026-10) the files are dated the Thursday of their price week, captures from Thursday 05:06 "
        "UTC on (some already on Wednesday) show that week's files, and all 35 Friday captures (earliest 00:30 "
        "UTC) do; none shows a bulletin posted after its Thursday. Holiday weeks (Ascension, Christmas) carry the "
        "Thursday date too, but no Friday capture covers one."
    ),
)
# Before 2022 the bulletin skipped Easter week and up to two weeks over Christmas (price dates 21 days apart, e.g.
# 2020-12-21 -> 2021-01-11); with the 4-day release lag the newest value is then 25 days old just before the next
# one arrives. Since 2022-04-25 there is one price date every week.
_MAX_AGE = 28

SERIES: List[FuelSeries] = [
    FuelSeries(
        id="oil_bulletin_diesel",
        provider="oil_bulletin",
        key="EU_price_wo_tax_diesel",
        unit="EUR/1000 l",
        period="day",
        release=_RELEASE,
        max_age=_MAX_AGE,
        vintage="latest_revision",
        description=(
            "EU-27 weighted average consumer price of automotive diesel, net of duties and taxes (EC Weekly Oil "
            "Bulletin), weekly, labelled with its price date (Monday)."
        ),
        history="2005-01-03",
        revision_days=21,
        extra={"unit_row": "1000 l"},
    ),
    FuelSeries(
        id="oil_bulletin_heating_oil",
        provider="oil_bulletin",
        key="EU_price_wo_tax_heating_oil",
        unit="EUR/1000 l",
        period="day",
        release=_RELEASE,
        max_age=_MAX_AGE,
        vintage="latest_revision",
        description=(
            "EU-27 weighted average consumer price of heating gas oil, net of duties and taxes (EC Weekly Oil "
            "Bulletin), weekly, labelled with its price date (Monday)."
        ),
        history="2005-01-03",
        revision_days=21,
        extra={"unit_row": "1000 l"},
    ),
    FuelSeries(
        id="oil_bulletin_fuel_oil",
        provider="oil_bulletin",
        key="EU_price_wo_tax_fuel_oil_1",
        unit="EUR/t",
        period="day",
        release=_RELEASE,
        max_age=_MAX_AGE,
        vintage="latest_revision",
        description=(
            "EU-27 weighted average price of low-sulphur residual fuel oil (sulphur at most 1 %, offtakes under "
            "2 000 t a month), net of duties and taxes (EC Weekly Oil Bulletin), weekly, labelled with its price "
            "date (Monday)."
        ),
        history="2005-01-03",
        revision_days=21,
        extra={"unit_row": "t"},
    ),
]


def find_history_link(page: str) -> str:
    """The absolute download URL of the history workbook on the bulletin page."""
    links = sorted(set(_LINK.findall(page)))
    if not links:
        raise FuelSourceError(
            f"FuelSource: Weekly Oil Bulletin: no link to {FILE_NAME} on {PAGE_URL}; the page layout or the file "
            "name changed"
        )
    if len(links) > 1:
        raise FuelSourceError(f"FuelSource: Weekly Oil Bulletin: {len(links)} different links to {FILE_NAME}: {links}")
    link = links[0]
    return link if link.startswith("http") else BASE_URL + link


def parse_history(content: bytes, series: Sequence[FuelSeries]) -> Dict[str, pd.Series]:
    """The weekly values of each series from the history workbook, indexed by price date."""
    try:
        book = pd.ExcelFile(io.BytesIO(content), engine="openpyxl")
    except Exception as exc:  # noqa: BLE001 - zipfile/openpyxl raise many types for a broken file
        raise FuelSourceError(f"FuelSource: Weekly Oil Bulletin: {FILE_NAME} is not a readable xlsx ({exc})") from None
    if SHEET not in book.sheet_names:
        raise FuelSourceError(
            f"FuelSource: Weekly Oil Bulletin: no sheet {SHEET!r} in {FILE_NAME}; sheets: {book.sheet_names}"
        )
    raw = book.parse(SHEET, header=None)
    # The header row holds the column codes (`EU_price_wo_tax_diesel`, ...), two rows below it the units.
    header = next(
        (i for i in range(min(10, len(raw))) if any(str(v).startswith("EU_price_wo_tax_") for v in raw.iloc[i])), None
    )
    if header is None:
        raise FuelSourceError(f"FuelSource: Weekly Oil Bulletin: no 'EU_price_wo_tax_*' header in sheet {SHEET!r}")
    names = [str(v).strip() for v in raw.iloc[header]]
    units = [str(v).strip() for v in raw.iloc[header + 2]] if len(raw) > header + 2 else []
    body = raw.iloc[header + 1 :]
    dates = pd.to_datetime(body.iloc[:, 0].where(body.iloc[:, 0].map(_is_date)), errors="coerce")
    rows = body[dates.notna()]
    dates = pd.DatetimeIndex(dates[dates.notna()]).normalize()
    if len(dates) == 0:
        raise FuelSourceError(f"FuelSource: Weekly Oil Bulletin: no dated rows in sheet {SHEET!r}")
    if dates.has_duplicates:
        twice = sorted({f"{d:%Y-%m-%d}" for d in dates[dates.duplicated()]})[:5]
        raise FuelSourceError(f"FuelSource: Weekly Oil Bulletin: price date(s) {twice} appear twice")

    out: Dict[str, pd.Series] = {}
    for spec in series:
        if names.count(spec.key) != 1:
            raise FuelSourceError(
                f"FuelSource: Weekly Oil Bulletin: column {spec.key!r} found {names.count(spec.key)} times in sheet "
                f"{SHEET!r} (expected once)"
            )
        column = names.index(spec.key)
        unit = units[column] if column < len(units) else ""
        if spec.extra.get("unit_row") and unit != spec.extra["unit_row"]:
            raise FuelSourceError(
                f"FuelSource: Weekly Oil Bulletin: {spec.key} is per {unit!r}, expected {spec.extra['unit_row']!r}"
            )
        cells = rows.iloc[:, column]
        values = pd.to_numeric(cells, errors="coerce")
        bad = cells.notna() & values.isna()
        if bad.any():
            raise FuelSourceError(
                f"FuelSource: Weekly Oil Bulletin: non-numeric {spec.key} on {list(dates[bad.to_numpy()][:3].strftime('%Y-%m-%d'))}"
            )
        out[spec.id] = pd.Series(values.to_numpy(dtype=float), index=dates).dropna().sort_index()
    return out


def _is_date(value: Any) -> bool:
    return isinstance(value, (pd.Timestamp, datetime.date))


class OilBulletinProvider(Provider):
    name = "oil_bulletin"
    attribution = (
        "European Commission, Weekly Oil Bulletin (reproduction authorised provided the source is acknowledged)"
    )

    def fetch(
        self, http: Any, series: Sequence[FuelSeries], since: pd.Timestamp, until: pd.Timestamp
    ) -> Dict[str, pd.Series]:
        page = http.get(PAGE_URL, "Weekly Oil Bulletin page")
        link = find_history_link(page.text)
        workbook = http.get(link, f"Weekly Oil Bulletin {FILE_NAME}")
        content = workbook.content
        if not content.startswith(b"PK"):
            raise FuelSourceError(f"FuelSource: Weekly Oil Bulletin: {link} did not return an xlsx file")
        return parse_history(content, series)


PROVIDER = OilBulletinProvider()
