"""FuelSource provider: Eurostat Comext, German and Polish imports of bituminous coal (CN 27011900) as a unit value.

Dataset DS-045409, `M.<reporter>.WORLD.27011900.1.<indicator>` (flow 1 = imports) as SDMX-CSV. The unit value is
VALUE_IN_EUROS / (QUANTITY_IN_100KG / 10) in EUR per tonne: an average over every grade and origin imported that month,
a rough proxy of the coal price that is noisy in a month with a small quantity.
"""

from __future__ import annotations

import csv
import io
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from epftoolbox2._clock import settled_now

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

BASE_URL = "https://ec.europa.eu/eurostat/api/comext/dissemination/sdmx/2.1/data/DS-045409"
PRODUCT = "27011900"
VALUE, QUANTITY = "VALUE_IN_EUROS", "QUANTITY_IN_100KG"
_COLUMNS = ("reporter", "indicators", "TIME_PERIOD", "OBS_VALUE")


def parse_csv(text: str) -> Dict[str, Dict[str, pd.Series]]:
    """`{reporter: {indicator: monthly series}}` from an SDMX-CSV answer."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    if reader.fieldnames is None or any(c not in reader.fieldnames for c in _COLUMNS):
        raise FuelSourceError(f"Eurostat Comext: unexpected CSV header {reader.fieldnames}; expected {_COLUMNS}")
    rows: Dict[str, Dict[str, Dict[pd.Timestamp, float]]] = {}
    for row in reader:
        label = row["TIME_PERIOD"]
        try:
            # By format: `pd.Period` reads "July" as July of the year 1, which pandas 3 accepts.
            period = pd.Timestamp(pd.to_datetime(label, format="%Y-%m"))
            number = float(row["OBS_VALUE"]) if row["OBS_VALUE"] not in ("", None) else np.nan
        except (ValueError, TypeError):
            raise FuelSourceError(
                f"Eurostat Comext: unparsable row (TIME_PERIOD {label!r}, OBS_VALUE {row['OBS_VALUE']!r})"
            ) from None
        slot = rows.setdefault(row["reporter"], {}).setdefault(row["indicators"], {})
        if period in slot:
            raise FuelSourceError(f"Eurostat Comext: duplicate {row['reporter']}/{row['indicators']} for {label}")
        slot[period] = number
    return {rep: {ind: pd.Series(d, dtype=float).sort_index() for ind, d in inds.items()} for rep, inds in rows.items()}


def unit_value(value: pd.Series, quantity: pd.Series) -> pd.Series:
    """EUR per tonne; NaN where either is missing or the quantity is not positive."""
    both = pd.concat([value, quantity / 10.0], axis=1, keys=["v", "t"])
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = both["v"] / both["t"].where(both["t"] > 0)
    return uv.replace([np.inf, -np.inf], np.nan).dropna().astype(float)


class EurostatProvider(Provider):
    name = "eurostat"
    attribution = "Eurostat, Comext international trade in goods (DS-045409), CC BY 4.0"

    def fetch(self, http, series: Sequence[FuelSeries], since, until) -> Dict[str, pd.Series]:
        reporters = sorted({s.key for s in series})
        start = pd.Timestamp(since).strftime("%Y-%m")
        url = f"{BASE_URL}/M.{'+'.join(reporters)}.WORLD.{PRODUCT}.1.{VALUE}+{QUANTITY}"
        response = http.get(url, "Eurostat Comext", params={"startPeriod": start, "format": "SDMX-CSV"})
        parsed = parse_csv(response.text)
        out: Dict[str, pd.Series] = {}
        for s in series:
            inds = parsed.get(s.key, {})
            if VALUE not in inds or QUANTITY not in inds:
                if pd.Timestamp(since) < settled_now().tz_localize(None).normalize() - pd.Timedelta(days=200):
                    raise FuelSourceError(f"Eurostat Comext: no {VALUE}/{QUANTITY} for reporter {s.key} from {start}")
                out[s.id] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
                continue
            out[s.id] = unit_value(inds[VALUE], inds[QUANTITY])
        return out


PROVIDER = EurostatProvider()

_RELEASE = Release(
    "monthly",
    months_after=3,
    day_of_month=25,
    time="00:00",
    zone="UTC",
    note=(
        "Detailed intra-EU monthly data are due ~10 weeks after the month; July 2026 appeared with LAST UPDATE "
        "2026-10-16 11:00 (measured 2026-11-08, August not yet there). Day 25 of M+3 leaves ~9 days of margin "
        "over that mid-month update."
    ),
)


def _series(sid: str, reporter: str, country: str) -> FuelSeries:
    return FuelSeries(
        id=sid,
        provider="eurostat",
        key=reporter,
        unit="EUR/t",
        period="month",
        release=_RELEASE,
        # Age at the release (day 25 of M+3) is ~86 days and grows to ~116 before the next one; 130 keeps a margin.
        max_age=130,
        vintage="latest_revision",
        # Comext restates recent months and the previous year; assumed, not measured.
        revision_days=400,
        description=f"Eurostat Comext: {country} import unit value of bituminous coal (CN 27011900), all origins",
        history="1988-01-01",
    )


SERIES: List[FuelSeries] = [
    _series("eurostat_coal_uv_de", "DE", "German"),
    _series("eurostat_coal_uv_pl", "PL", "Polish"),
]
