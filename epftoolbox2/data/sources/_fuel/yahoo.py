"""FuelSource provider: Yahoo Finance daily bars (chart endpoint `query1.finance.yahoo.com/v8/finance/chart`).

Each value is the CLOSE of a daily bar (`indicators.quote[0].close`; `adjclose` is identical for these tickers,
checked on their full histories on 2026-11-08), labelled with the bar's trading date in the EXCHANGE's local
calendar: Yahoo stamps a bar at its start in UTC (NYMEX futures at 00:00 New York, i.e. 04:00 or 05:00 UTC; LSE
bars at 08:00 London, i.e. 07:00 or 08:00 UTC), so the UTC date is not the trading date. The zone comes from
`meta.exchangeTimezoneName` (with its DST rules; `meta.gmtoffset` is only today's offset). NYMEX evening trading
(from 18:00 New York) belongs to the next trading day: Yahoo's daily bars follow it (no Sunday bars, although the
hourly bars show Sunday-evening trading).

The bar still in progress is never returned: a bar stamped with `meta.regularMarketTime` (the last trade, e.g.
11:50 New York on a Friday) or starting inside `meta.currentTradingPeriod.regular` while that session has not
ended is the live one, and during the NYMEX evening session it is stamped on the previous calendar date, i.e.
labelled one day too early. (Over a weekend the LSE's current period is still Friday's ended session, so Friday's
bar is kept; NYMEX's is the New York calendar day, 00:00-23:59.) The newest
complete bar first holds the last trade at the session end; Yahoo replaces it by the settlement later (on
2026-11-08 Friday 2026-11-06's Brent close equalled the 16:59 New York hourly close, Thursday's equalled no
late-session hourly close but lay inside the 14:00-15:00 settlement hour), hence `latest_revision`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from epftoolbox2._clock import settled_now

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
BACKUP_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
# A range this long that holds no complete bar means the feed is broken or frozen, not a holiday.
EMPTY_WARNING_DAYS = 7

_RELEASE_NOTE = (
    "Conservative: trading day X known 06:00 Europe/Brussels on X+1, at least 6 h after the session end. {market} "
    "Read 2026-11-08 (Sunday): the newest complete bar was Friday 2026-11-06, labelled with its exchange-local date; "
    "the live bar is never returned. Yahoo's own posting delay was not measured (it is minutes for delayed quotes, "
    "and the settlement replaces the last trade later, see the module docstring)."
)
_NYMEX = (
    "NYMEX trades until 17:00 New York (23:00 Brussels, 22:00 in the weeks the US and EU DST switches differ) and "
    "settles at 14:30 New York; the next session opens at 18:00 New York."
)

TTF_FRONT = FuelSeries(
    id="ttf_front",
    provider="yahoo",
    key="TTF=F",
    unit="EUR/MWh",
    period="day",
    release=Release(
        "after_day", days_after=1, time="06:00", zone="Europe/Brussels", note=_RELEASE_NOTE.format(market=_NYMEX)
    ),
    max_age=10,
    vintage="latest_revision",
    description=(
        "Dutch TTF natural gas front-month future (NYMEX TTF, Yahoo TTF=F), daily close; rolls to the next month "
        "at expiry (level jumps)."
    ),
    history="2017-10-23",
    revision_days=7,
    extra={"currency": "EUR"},
)
"""Not in `SERIES`: on 2026-11-08 Yahoo served no daily history for TTF=F (every period1/period2 or range request
returned only the live bar; its monthly bars are null from 2026-06, and expired contract tickers such as
TTFX26.NYM answer 404), so the series cannot be built. Add it back to `SERIES` once a daily request returns
history again."""

SERIES: List[FuelSeries] = [
    FuelSeries(
        id="brent_front",
        provider="yahoo",
        key="BZ=F",
        unit="USD/bbl",
        period="day",
        release=Release(
            "after_day", days_after=1, time="06:00", zone="Europe/Brussels", note=_RELEASE_NOTE.format(market=_NYMEX)
        ),
        max_age=10,
        vintage="latest_revision",
        description=(
            "Brent crude front-month future (NYMEX Brent Last Day Financial, Yahoo BZ=F), daily settlement; rolls "
            "to the next month at expiry (level jumps, e.g. 117.64 -> 104.77 over the 2026-10-30 roll)."
        ),
        history="2007-07-30",
        revision_days=7,
        extra={"currency": "USD"},
    ),
    FuelSeries(
        id="api2_front",
        provider="yahoo",
        key="MTF=F",
        unit="USD/t",
        period="day",
        release=Release(
            "after_day", days_after=1, time="06:00", zone="Europe/Brussels", note=_RELEASE_NOTE.format(market=_NYMEX)
        ),
        max_age=10,
        vintage="latest_revision",
        description=(
            "Rotterdam coal API2 CIF ARA front-month future (NYMEX MTF, Yahoo MTF=F), daily close; thinly traded, "
            "rolls at expiry. Frozen: Yahoo has no value after 2025-12-26, so from 2026-01-06 the staleness limit "
            "makes it NaN."
        ),
        history="2010-12-17",
        revision_days=7,
        extra={"currency": "USD"},
    ),
    FuelSeries(
        id="eua_etc",
        provider="yahoo",
        key="CO2.L",
        unit="EUR/unit",
        period="day",
        release=Release(
            "after_day",
            days_after=1,
            time="06:00",
            zone="Europe/Brussels",
            note=_RELEASE_NOTE.format(
                market="LSE closes 16:30 London (17:30 Brussels; closing auction to 16:35 London)."
            ),
        ),
        max_age=10,
        vintage="latest_revision",
        description=(
            "SparkChange Physical Carbon EUA ETC on the LSE (Yahoo CO2.L, quoted in EUR), daily close: an EU "
            "carbon allowance spot proxy (one unit is backed by about one EUA, less the product fee); no roll."
        ),
        history="2021-10-18",
        revision_days=7,
        extra={"currency": "EUR"},
    ),
]


def _unix(day: pd.Timestamp) -> int:
    return int(pd.Timestamp(day).tz_localize("UTC").timestamp())


def _number(value: Any, ticker: str) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: non-numeric close {value!r}")
    return float(value)


def parse_chart(
    payload: Any, ticker: str, currency: Optional[str] = None, now: Optional[pd.Timestamp] = None
) -> pd.Series:
    """The complete daily closes of one chart answer, labelled with the exchange-local trading date. `now` (UTC,
    default the clock, never ahead of the machine's: `settled_now`) decides whether the current trading session has
    ended."""
    chart = payload.get("chart") if isinstance(payload, dict) else None
    if not isinstance(chart, dict):
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: unexpected answer (no 'chart' object)")
    if chart.get("error"):
        error = chart["error"]
        detail = error.get("description") or error.get("code") if isinstance(error, dict) else error
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: {detail}")
    results = chart.get("result")
    if not isinstance(results, list) or not results or not isinstance(results[0], dict):
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: unexpected answer (no chart result)")
    result = results[0]
    meta = result.get("meta") or {}
    if meta.get("dataGranularity") not in (None, "1d"):
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: expected daily bars, got {meta.get('dataGranularity')!r}")
    if currency and meta.get("currency") != currency:
        raise FuelSourceError(
            f"FuelSource: Yahoo {ticker}: quoted in {meta.get('currency')!r}, expected {currency!r}; the listing "
            "changed, so the unit in the catalogue would be wrong"
        )
    zone = meta.get("exchangeTimezoneName")
    try:
        pd.Timestamp("2000-01-01", tz=zone)
    except Exception:
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: unknown exchange time zone {zone!r}") from None
    stamps = result.get("timestamp") or []
    if not stamps:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    try:
        closes = result["indicators"]["quote"][0]["close"]
    except (KeyError, IndexError, TypeError):
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: unexpected answer (no indicators.quote[0].close)") from None
    if not isinstance(closes, list) or len(closes) != len(stamps):
        raise FuelSourceError(
            f"FuelSource: Yahoo {ticker}: {len(stamps)} timestamps but a close array that does not match"
        )
    try:
        instants = pd.to_datetime(pd.Series(stamps, dtype="int64"), unit="s", utc=True)
    except (TypeError, ValueError, OverflowError):
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: non-integer bar timestamps") from None
    values = pd.Series([_number(v, ticker) for v in closes], dtype=float)

    live = pd.Series(False, index=values.index)
    if isinstance(meta.get("regularMarketTime"), int):
        live |= pd.Series(stamps) == meta["regularMarketTime"]
    regular = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    if isinstance(regular.get("start"), int):
        now = settled_now() if now is None else pd.Timestamp(now)
        ended = isinstance(regular.get("end"), int) and now.timestamp() >= regular["end"]
        if not ended:
            live |= pd.Series(stamps) >= regular["start"]
    keep = ~live & values.notna()
    local = pd.DatetimeIndex(instants[keep]).tz_convert(zone)
    periods = local.tz_localize(None).normalize()
    out = pd.Series(values[keep].to_numpy(), index=periods, dtype=float)
    if out.index.has_duplicates:
        days = sorted({f"{d:%Y-%m-%d}" for d in out.index[out.index.duplicated()]})[:5]
        raise FuelSourceError(f"FuelSource: Yahoo {ticker}: two complete bars on the trading day(s) {days}")
    return out.sort_index()


class YahooProvider(Provider):
    name = "yahoo"
    attribution = "Yahoo Finance (finance.yahoo.com), chart data; exchange prices delayed"

    def fetch(
        self, http: Any, series: Sequence[FuelSeries], since: pd.Timestamp, until: pd.Timestamp
    ) -> Dict[str, pd.Series]:
        since = pd.Timestamp(since).normalize()
        until = pd.Timestamp(until).normalize()
        # Bars start between 04:00 and 08:00 UTC on their trading day; one day of margin on both sides.
        params = {
            "period1": _unix(since - pd.Timedelta(days=1)),
            "period2": _unix(until + pd.Timedelta(days=2)),
            "interval": "1d",
        }
        out: Dict[str, pd.Series] = {}
        for spec in series:
            payload = self._get(http, spec.key, params)
            got = parse_chart(payload, spec.key, spec.extra.get("currency"))
            inside = got[(got.index >= since) & (got.index <= until)]
            if inside.empty and (until - since).days >= EMPTY_WARNING_DAYS:
                logger = getattr(http, "logger", None)
                if logger is not None:
                    logger.warning(
                        f"FuelSource: Yahoo {spec.key} ({spec.id}) has no complete daily bar between {since:%Y-%m-%d} "
                        f"and {until:%Y-%m-%d} (history starts {spec.history or 'unknown'}); its column stays NaN"
                    )
            out[spec.id] = got
        return out

    @staticmethod
    def _get(http: Any, ticker: str, params: Dict[str, Any]) -> Any:
        label = f"Yahoo Finance chart {ticker}"
        try:
            response = http.get(CHART_URL.format(ticker=ticker), label, params=params)
        except FuelSourceError as first:
            if "HTTP 404" in str(first):
                raise FuelSourceError(f"{first} (unknown or delisted ticker {ticker!r})") from None
            try:
                response = http.get(BACKUP_URL.format(ticker=ticker), f"{label} (query2)", params=params)
            except FuelSourceError:
                raise first from None
        try:
            return response.json()
        except ValueError:
            raise FuelSourceError(f"FuelSource: {label}: the answer is not JSON") from None


PROVIDER = YahooProvider()
