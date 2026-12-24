"""FuelSource provider: IMF Primary Commodity Prices (PCPS), monthly averages in USD, through SDMX 2.1.

`G001.<INDICATOR>.USD.M` for several indicators in one request (`+` joins them). The answer is SDMX structure-specific
XML: one `Series` per indicator with `Obs` elements `TIME_PERIOD="2026-M09"`, `OBS_VALUE`.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Dict, List, Sequence

import pandas as pd

from epftoolbox2._clock import settled_now

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

BASE_URL = "https://api.imf.org/external/sdmx/2.1/data/PCPS"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_sdmx(text: str) -> Dict[str, pd.Series]:
    """`{indicator: monthly series}` from an SDMX-ML structure-specific answer; refuses a DTD."""
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise FuelSourceError("IMF: refusing to parse a response that declares a DTD")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise FuelSourceError(f"IMF: the answer is not valid XML: {exc}") from exc
    if _local(root.tag) != "StructureSpecificData":
        raise FuelSourceError(f"IMF: unexpected root element {_local(root.tag)!r}; expected StructureSpecificData")
    out: Dict[str, pd.Series] = {}
    for element in root.iter():
        if _local(element.tag) != "Series":
            continue
        indicator = element.get("INDICATOR")
        if not indicator:
            raise FuelSourceError("IMF: a Series element has no INDICATOR attribute")
        periods, values = [], []
        for obs in element:
            if _local(obs.tag) != "Obs":
                continue
            label, value = obs.get("TIME_PERIOD", ""), obs.get("OBS_VALUE")
            year, sep, month = label.partition("-M")
            if not sep or not year.isdigit() or not month.isdigit() or not 1 <= int(month) <= 12:
                raise FuelSourceError(f"IMF: {indicator}: unexpected TIME_PERIOD {label!r}; expected like '2026-M09'")
            if value in (None, ""):
                continue
            try:
                number = float(value)
            except ValueError:
                raise FuelSourceError(f"IMF: {indicator}: non-numeric OBS_VALUE {value!r} for {label}") from None
            periods.append(pd.Timestamp(int(year), int(month), 1))
            values.append(number)
        out[indicator] = pd.Series(values, index=pd.DatetimeIndex(periods), dtype=float).sort_index()
    return out


class ImfProvider(Provider):
    name = "imf"
    attribution = "International Monetary Fund, Primary Commodity Price System (PCPS); (c) IMF, all rights reserved"

    def fetch(self, http, series: Sequence[FuelSeries], since, until) -> Dict[str, pd.Series]:
        keys = sorted({s.key for s in series})
        start = pd.Timestamp(since).strftime("%Y-%m")
        url = f"{BASE_URL}/G001.{'+'.join(keys)}.USD.M"
        response = http.get(url, "IMF PCPS", params={"startPeriod": start}, headers={"Accept": "application/xml"})
        parsed = parse_sdmx(response.text)
        out: Dict[str, pd.Series] = {}
        for s in series:
            got = parsed.get(s.key)
            if got is None or got.empty:
                # An empty answer is fine only for a range after the newest published month.
                if pd.Timestamp(since) < settled_now().tz_localize(None).normalize() - pd.Timedelta(days=120):
                    raise FuelSourceError(f"IMF: no observations for {s.key} from {start}")
                got = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            out[s.id] = got
        return out


PROVIDER = ImfProvider()

_RELEASE = Release(
    "monthly",
    months_after=1,
    day_of_month=15,
    time="00:00",
    zone="UTC",
    note=(
        "Dataset PUBLICATION_DATE 2026-10-06 17:27 UTC holds September 2026 as newest month and, on 2026-11-08, "
        "October is not yet published: IMF releases in the first week of M+1. Day 15 is a conservative margin; no "
        "release calendar was found to cite."
    ),
)


def _series(sid: str, key: str, unit: str, description: str) -> FuelSeries:
    return FuelSeries(
        id=sid,
        provider="imf",
        key=key,
        unit=unit,
        period="month",
        release=_RELEASE,
        max_age=75,
        vintage="latest_revision",
        description=description,
        history="1992-01-01",
    )


SERIES: List[FuelSeries] = [
    _series("imf_gas_eu", "PNGASEU", "USD/MMBtu", "IMF PCPS: natural gas, Europe (Dutch TTF), monthly average"),
    _series("imf_coal_au", "PCOALAU", "USD/t", "IMF PCPS: coal, Australia, monthly average"),
    _series("imf_coal_za", "PCOALSA", "USD/t", "IMF PCPS: coal, South Africa, monthly average"),
    _series("imf_brent", "POILBRE", "USD/bbl", "IMF PCPS: Brent crude oil, monthly average"),
]
