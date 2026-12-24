"""FuelSource provider: ECB euro foreign exchange reference rates (ECB Data Portal, dataflow EXR, keyless).

`https://data-api.ecb.europa.eu/service/data/EXR/D.<CCY1>+<CCY2>.EUR.SP00.A?format=csvdata` answers one CSV row per
currency and TARGET business day: `CURRENCY`, `TIME_PERIOD` (the reference date, `YYYY-MM-DD`), `OBS_VALUE` (units of
the currency per EUR). The rate is the concertation fixing at 14:15 CET on the reference date and is published at about
16:00 CET the same day (measured 2026-11-08: Last-Modified of a file with the 2026-11-06 rate was 14:57 GMT, i.e.
15:57 CET). A day on which the rate is not fixed (TARGET holiday) has no row, or, until 2012, a row without value
(`OBS_STATUS` H); both are left out. A range without any row answers 200 with an empty body.
"""

from __future__ import annotations

import csv
import io
from typing import Dict, List, Sequence

import pandas as pd

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.{currencies}.EUR.SP00.A"
# TARGET closures (Christmas to New Year, Easter) are at most 4 business days: a request starts this many days
# before `since`, so a range of only weekend days still contains data.
LOOKBACK_DAYS = 10
REQUIRED_COLUMNS = ("CURRENCY", "TIME_PERIOD", "OBS_VALUE")


def parse_rates(text: str, label: str) -> Dict[str, pd.Series]:
    """Rates per currency from the CSV of an EXR answer; rows without a value are dropped."""
    text = text.lstrip("﻿")
    if not text.strip():
        return {}
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise FuelSourceError(
            f"FuelSource: {label}: the answer has no column(s) {missing}; got {(reader.fieldnames or [])[:8]}"
        )
    rows: Dict[str, Dict[pd.Timestamp, float]] = {}
    for line in reader:
        currency, period, value = line["CURRENCY"], line["TIME_PERIOD"], (line["OBS_VALUE"] or "").strip()
        if not value:
            continue
        try:
            day = pd.Timestamp(pd.to_datetime(period, format="%Y-%m-%d"))
            rate = float(value)
        except (ValueError, TypeError):
            raise FuelSourceError(
                f"FuelSource: {label}: unreadable row {currency} {period!r} {value!r} (expected YYYY-MM-DD and a number)"
            ) from None
        if day in rows.setdefault(currency, {}):
            raise FuelSourceError(f"FuelSource: {label}: {currency} has two rates for {period}")
        rows[currency][day] = rate
    return {c: pd.Series(r, dtype=float).sort_index() for c, r in rows.items()}


class EcbProvider(Provider):
    name = "ecb"
    attribution = "European Central Bank (ECB Data Portal)"

    def fetch(self, http, series: Sequence[FuelSeries], since: pd.Timestamp, until: pd.Timestamp):
        currencies = sorted({s.key for s in series})
        label = f"ECB EXR {'+'.join(currencies)}"
        start = pd.Timestamp(since).normalize() - pd.Timedelta(days=LOOKBACK_DAYS)
        params = {
            "format": "csvdata",
            "detail": "dataonly",
            "startPeriod": start.strftime("%Y-%m-%d"),
            "endPeriod": pd.Timestamp(until).normalize().strftime("%Y-%m-%d"),
        }
        response = http.get(URL.format(currencies="+".join(currencies)), label, params=params)
        rates = parse_rates(response.text, label)
        out: Dict[str, pd.Series] = {}
        for s in series:
            if s.key not in rates or rates[s.key].empty:
                raise FuelSourceError(
                    f"FuelSource: {label}: no {s.key} rates between {params['startPeriod']} and {params['endPeriod']} "
                    f"(the ECB series starts {s.history or 'in 1999'}); is the range before the start or the code wrong?"
                )
            out[s.id] = rates[s.key]
        return out


PROVIDER = EcbProvider()

_RELEASE = Release(
    "after_day",
    days_after=1,
    time="00:00",
    zone="Europe/Berlin",
    note=(
        "The ECB fixes the rate at 14:15 CET and publishes it about 16:00 CET on the reference day (measured "
        "2026-11-08: file of 2026-11-06 last modified 14:57 GMT). Known from 00:00 Berlin on the next day, so an "
        "issue before that day's 16:00 uses the previous business day's rate."
    ),
)

_CURRENCIES = ("USD", "GBP", "PLN", "CZK", "HUF", "RON", "SEK", "NOK", "DKK", "CHF")

SERIES: List[FuelSeries] = [
    FuelSeries(
        id=f"ecb_{ccy.lower()}",
        provider="ecb",
        key=ccy,
        unit=f"{ccy} per EUR",
        period="day",
        release=_RELEASE,
        max_age=10,
        vintage="snapshot",
        description=f"ECB euro foreign exchange reference rate, {ccy} per EUR (TARGET business days)",
        history="1999-01-04",
    )
    for ccy in _CURRENCIES
]
