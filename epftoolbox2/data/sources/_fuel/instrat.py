"""FuelSource provider: EU ETS allowance (EUA) primary-auction clearing price via the Instrat energy API (keyless).

`GET https://energy-api.instrat.pl/api/v2/prices/co2?date_from=<ISO>&date_to=<ISO>` answers a JSON list of
`{"price": 87.51, "date": "2026-11-06T10:00:18Z", "indeks": "t3pa", "volume": 1548000}`. Measured 2026-11-08:

- Without parameters only the last ~6 months come back; dates must be full ISO timestamps (`2026-11-01` is a 422).
- The whole history (2012-01-03 on) is one answer of 2950 rows (no row cap seen); a sub-range gives the same rows;
  `date_to` is exclusive.
- `date` is the true UTC instant of the auction close (10:00Z = 11:00 CET in winter; always 11:00 Berlin, or 15:00
  Berlin for a second auction in 2012-13). The label is its Europe/Berlin date; no row crosses midnight.
- `indeks` is `t3pa` (2886 rows, phase 3/4 EUAs, 2012-10-26 on) or `t2pa` (64 rows, phase 2, 2012-01 to 2013-04).
  Only `t3pa` is kept. Any other value of `indeks` raises, so a new product is never mixed in silently.
- In 2012-13 some days have two t3pa auctions (11:00 and 15:00 Berlin): the volume-weighted mean price of the day.
"""

from __future__ import annotations

from typing import List, Sequence

import pandas as pd

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

URL = "https://energy-api.instrat.pl/api/v2/prices/co2"
AUCTION_ZONE = "Europe/Berlin"
KEPT_INDEX = "t3pa"
KNOWN_INDICES = ("t2pa", "t3pa")


def parse_auctions(payload, label: str) -> pd.Series:
    """Daily auction price (volume-weighted over the day's t3pa auctions) labelled with the Berlin date."""
    if not isinstance(payload, list):
        raise FuelSourceError(f"FuelSource: {label}: expected a JSON list, got {type(payload).__name__}")
    records = []
    for row in payload:
        try:
            index, price, volume = row["indeks"], float(row["price"]), float(row["volume"])
            instant = pd.Timestamp(row["date"])
        except (KeyError, TypeError, ValueError):
            raise FuelSourceError(f"FuelSource: {label}: unreadable row {row!r}") from None
        if instant.tzinfo is None:
            raise FuelSourceError(f"FuelSource: {label}: row {row!r} has a date without a time zone")
        if index not in KNOWN_INDICES:
            raise FuelSourceError(f"FuelSource: {label}: unknown auction index {index!r} in {row!r}")
        if index == KEPT_INDEX:
            records.append((instant.tz_convert(AUCTION_ZONE).tz_localize(None).normalize(), price, volume))
    if not records:
        return pd.Series(dtype=float)
    frame = pd.DataFrame(records, columns=["day", "price", "volume"])
    frame["weighted"] = frame["price"] * frame["volume"]
    grouped = frame.groupby("day")
    volume = grouped["volume"].sum()
    mean = grouped["price"].mean()
    out = (grouped["weighted"].sum() / volume.where(volume > 0)).fillna(mean)
    return out.astype(float).sort_index()


class InstratProvider(Provider):
    name = "instrat"
    attribution = "EEX primary auction results via Instrat energy-api (energy.instrat.pl)"

    def fetch(self, http, series: Sequence[FuelSeries], since: pd.Timestamp, until: pd.Timestamp):
        label = "Instrat EUA auction"
        params = {
            "date_from": (pd.Timestamp(since).normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"),
            # date_to is exclusive and the label is the Berlin date: two days past `until` covers all of it
            "date_to": (pd.Timestamp(until).normalize() + pd.Timedelta(days=2)).strftime("%Y-%m-%dT00:00:00Z"),
        }
        response = http.get(URL, label, params=params)
        try:
            payload = response.json()
        except ValueError:
            raise FuelSourceError(f"FuelSource: {label}: the answer is not JSON") from None
        prices = parse_auctions(payload, label)
        if prices.empty and pd.Timestamp(until) - pd.Timestamp(since) >= pd.Timedelta(days=60):
            raise FuelSourceError(f"FuelSource: {label}: no auctions between {since:%Y-%m-%d} and {until:%Y-%m-%d}")
        return {s.id: prices for s in series}


PROVIDER = InstratProvider()

SERIES: List[FuelSeries] = [
    FuelSeries(
        id="eua_auction",
        provider="instrat",
        key="t3pa",
        unit="EUR/tCO2",
        period="day",
        release=Release(
            "after_day",
            days_after=1,
            time="00:00",
            zone="Europe/Brussels",
            note=(
                "Auctions close 11:00 Berlin and the result is published right after; Instrat's mirror latency is "
                "unmeasured (latest row 2026-11-06 seen on Sunday 2026-11-08), so the result counts from 00:00 "
                "Brussels on the next day."
            ),
        ),
        max_age=35,
        vintage="snapshot",
        description="EUA primary-auction clearing price (EEX, via Instrat), labelled with the auction day",
        history="2012-10-26",
    )
]
