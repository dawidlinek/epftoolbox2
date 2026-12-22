"""FuelSource provider: Trading Hub Europe (THE), the German gas market area manager.

`the_gas` is THE's `VTPDailyAveragePrice` (EUR/MWh) from the keyless DataExport API, report "Final imbalance
energy" (`PricesEnergyImbalance`). It is the VTP index THE uses to form the daily imbalance prices: in every row
`VTPDailyAveragePriceSmallAdjPlus/Minus` are exactly +/-2 % of it and it lies between the positive and negative
imbalance prices (checked on all 1864 gas days 2021-10-01 to 2026-11-07 on 2026-11-08). The imbalance-price
fields are not used, so the swapped English labels THE warns about ("positiver Ausgleichsenergiepreis" is the
English "negative imbalance price") do not matter here.

Period label: the gas day X (06:00 Europe/Berlin on X to 06:00 on X+1), as the naive date X; the API's
`Gasday` is that date (manual section 4.1), and `startDate`/`endDate` select gas days, both included.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from epftoolbox2._clock import settled_now

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

URL = "https://api.tradinghub.eu/api/dataexport/xmlexport/PricesEnergyImbalance"
FIRST_GAS_DAY = pd.Timestamp("2021-10-01")  # market area THE starts; GASPOOL/NCG archives are not offered
PRICE_FIELD = "VTPDailyAveragePrice"
UNIT = "EUR/MWh"
# The full history (about 0.9 MB) comes in a few seconds; the manual warns very large exports take up to 90 s.
TIMEOUT = 120


def _today_berlin() -> pd.Timestamp:
    return settled_now().tz_convert("Europe/Berlin").tz_localize(None).normalize()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_prices(content: bytes, field: str = PRICE_FIELD) -> pd.Series:
    """`field` of each gas day in a `PricesEnergyImbalance` XML export, indexed by the naive gas day."""
    if not isinstance(content, (bytes, bytearray)):
        content = str(content).encode("utf-8")
    content = bytes(content).lstrip(b"\xef\xbb\xbf").strip()
    if b"<!DOCTYPE" in content[:2048].upper():
        raise FuelSourceError("THE: the answer carries a DTD; refused")
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise FuelSourceError(f"THE: PricesEnergyImbalance answer is not XML ({exc}): {content[:120]!r}") from None
    if _local(root.tag) != "PricesEnergyImbalance":
        raise FuelSourceError(f"THE: unexpected root element {_local(root.tag)!r}, expected 'PricesEnergyImbalance'")
    days: List[pd.Timestamp] = []
    values: List[float] = []
    for entry in root:
        if _local(entry.tag) != "PricesEnergyImbalance":
            continue
        fields = {_local(child.tag): child for child in entry}
        if "Gasday" not in fields or field not in fields:
            raise FuelSourceError(f"THE: an entry lacks 'Gasday' or {field!r}; elements: {sorted(fields)}")
        unit = fields.get("Unit")
        if unit is not None and (unit.text or "").strip() not in ("", UNIT):
            raise FuelSourceError(f"THE: unexpected unit {unit.text!r}, expected {UNIT!r}")
        day_text = (fields["Gasday"].text or "").strip()
        try:
            day = pd.Timestamp(pd.to_datetime(day_text, format="%Y-%m-%d"))
        except (ValueError, TypeError):
            raise FuelSourceError(f"THE: unexpected Gasday {day_text!r}, expected YYYY-MM-DD") from None
        text = (fields[field].text or "").strip()
        if text:
            try:
                value = float(text)
            except ValueError:
                raise FuelSourceError(f"THE: {field} of gas day {day_text} is not a number: {text!r}") from None
        else:
            value = np.nan  # xsi:nil
        days.append(day)
        values.append(value)
    out = pd.Series(values, index=pd.DatetimeIndex(days), dtype=float)
    if out.index.has_duplicates:
        duplicated = out.index[out.index.duplicated()].unique()[:5]
        raise FuelSourceError(f"THE: gas days listed twice: {list(duplicated.strftime('%Y-%m-%d'))}")
    return out.sort_index().dropna()


class TheProvider(Provider):
    name = "the"
    attribution = (
        "Trading Hub Europe GmbH (tradinghub.eu), DataExport API report 'Final imbalance energy'. THE's website "
        "disclaimer: content is THE's copyright; copying data needs THE's prior written consent and names THE as "
        "the source"
    )

    def fetch(
        self, http, series: Sequence[FuelSeries], since: pd.Timestamp, until: pd.Timestamp
    ) -> Dict[str, pd.Series]:
        since = pd.Timestamp(since).normalize()
        until = pd.Timestamp(until).normalize()
        if until < since:
            raise ValueError(f"THE: until {until:%Y-%m-%d} is before since {since:%Y-%m-%d}")
        out: Dict[str, pd.Series] = {}
        for spec in series:
            if until < FIRST_GAS_DAY:
                out[spec.id] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
                continue
            params = {"startDate": f"{max(since, FIRST_GAS_DAY):%Y-%m-%d}", "endDate": f"{until:%Y-%m-%d}"}
            response = http.get(
                URL, f"THE {spec.key} {params['startDate']}..{params['endDate']}", params=params, timeout=TIMEOUT
            )
            values = parse_prices(response.content, spec.key)
            # Gas days up to two days ago are always closed; a range that holds one must not come back empty.
            closed = _today_berlin() - pd.Timedelta(days=2)
            if values.empty and max(since, FIRST_GAS_DAY) <= min(until, closed):
                raise FuelSourceError(
                    f"THE: no {spec.key} for gas days {params['startDate']}..{params['endDate']}, which are published"
                )
            out[spec.id] = values
        return out


PROVIDER = TheProvider()

SERIES: List[FuelSeries] = [
    FuelSeries(
        id="the_gas",
        provider="the",
        key=PRICE_FIELD,
        unit=UNIT,
        period="day",
        release=Release(
            "after_day",
            days_after=2,
            time="06:00",
            zone="Europe/Berlin",
            note=(
                "THE DataExport manual (2026-10-27 edition) section 4.4: the previous gas day's preliminary values "
                "are replaced by final ones, older gas days are closed and stable; so gas day X is final from 06:00 "
                "Berlin on X+2, when X+1 ends. First seen: X on X+1 at 10:48 CEST (Sun 2026-10-11) and 15:25 CET "
                "(Sun 2026-11-08, newest X = 2026-11-07); weekday times unmeasured. No publication time is documented"
            ),
        ),
        max_age=10,
        vintage="latest_revision",
        revision_days=3,
        description=(
            "THE VTP daily average price (Germany), EUR/MWh, labelled with the gas day X (06:00 X to 06:00 X+1 "
            "Berlin); with an issue time from 06:00, D uses X <= D-2"
        ),
        history="2021-10-01",
        extra={"endpoint": "PricesEnergyImbalance", "market_area": "THE"},
    )
]
