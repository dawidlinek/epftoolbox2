"""FuelSource provider: Polish ARP steam-coal price indices PSCMI 1 and PSCMI 2 (polskirynekwegla.pl).

The site serves an incomplete TLS chain (no intermediate certificate). The missing intermediate, "Certum DV TLS G2
R39 CA" (fetched from the leaf's Authority Information Access URL, issued by Certum Trusted Root CA), is shipped in
`certs/` and added to certifi's bundle; certificate verification stays on.

JSON `coal-index/212/json`: `field_data_left_left.data` rows `{"date": "09.2026", "value2": PSCMI1 PLN/t,
"value3": PSCMI1 PLN/GJ}` and `field_right_left.data` rows with `value4` / `value5` for PSCMI 2; `series` lists the
field names.
"""

from __future__ import annotations

import atexit
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from requests.certs import where as certifi_bundle

from ._http import FuelSourceError
from .spec import FuelSeries, Provider, Release

URL = "https://polskirynekwegla.pl/coal-index/212/json"
CERT_DIR = Path(__file__).parent / "certs"
INTERMEDIATE = CERT_DIR / "certum_dv_tls_g2_r39_ca.pem"
_BLOCKS = ("field_data_left_left", "field_right_left")
_NAME = re.compile(r"PSCMI\s*(\d)\s*/\s*([TQ])\b", re.IGNORECASE)


def parse_indices(payload: Any) -> Dict[Tuple[str, str], pd.Series]:
    """`{(index number, 'T'|'Q'): monthly series}` ('T' = PLN/t, 'Q' = PLN/GJ) labelled with the first of the month."""
    if not isinstance(payload, dict):
        raise FuelSourceError("ARP: the JSON answer is not an object")
    out: Dict[Tuple[str, str], pd.Series] = {}
    for block_name in _BLOCKS:
        block = payload.get(block_name)
        if not isinstance(block, dict) or "data" not in block or "series" not in block:
            raise FuelSourceError(f"ARP: the JSON has no {block_name!r} block with data and series")
        for spec in block["series"]:
            match = _NAME.search(str(spec.get("name", "")))
            if not match:
                raise FuelSourceError(f"ARP: unrecognised series name {spec.get('name')!r} in {block_name}")
            field = spec.get("field")
            periods, values = [], []
            for row in block["data"]:
                label = str(row.get("date", ""))
                m = re.fullmatch(r"(\d{2})\.(\d{4})", label)
                if not m or not 1 <= int(m[1]) <= 12:
                    raise FuelSourceError(f"ARP: unexpected date {label!r}; expected 'MM.YYYY'")
                value = row.get(field)
                if value is None or value == "":
                    continue
                try:
                    values.append(float(value))
                except (TypeError, ValueError):
                    raise FuelSourceError(f"ARP: non-numeric {field} {value!r} for {label}") from None
                periods.append(pd.Timestamp(int(m[2]), int(m[1]), 1))
            out[(match[1], match[2].upper())] = pd.Series(values, index=pd.DatetimeIndex(periods), dtype=float)
    return out


class ArpProvider(Provider):
    name = "arp"
    attribution = "Agencja Rozwoju Przemysłu S.A., portal polskirynekwegla.pl (PSCMI coal price indices)"

    def __init__(self) -> None:
        self._bundle: Optional[str] = None

    def ca_bundle(self) -> str:
        """Path of certifi's bundle plus the shipped intermediate, in a private temporary directory."""
        if self._bundle is None or not Path(self._bundle).exists():
            if not INTERMEDIATE.exists():
                raise FuelSourceError(f"ARP: the shipped intermediate certificate {INTERMEDIATE} is missing")
            directory = tempfile.mkdtemp(prefix="epftoolbox2_arp_ca_")
            atexit.register(shutil.rmtree, directory, True)
            path = Path(directory) / "bundle.pem"
            path.write_text(
                Path(certifi_bundle()).read_text() + "\n" + INTERMEDIATE.read_text() + "\n", encoding="ascii"
            )
            self._bundle = str(path)
        return self._bundle

    def fetch(self, http, series: Sequence[FuelSeries], since, until) -> Dict[str, pd.Series]:
        response = http.get(URL, "ARP polskirynekwegla.pl coal index", ca_bundle=self.ca_bundle())
        try:
            payload = response.json()
        except ValueError as exc:
            raise FuelSourceError(f"ARP: the answer is not JSON: {exc}") from exc
        parsed = parse_indices(payload)
        out: Dict[str, pd.Series] = {}
        for s in series:
            number, kind = s.key.split(":")
            if (number, kind) not in parsed:
                raise FuelSourceError(f"ARP: PSCMI {number}/{kind} not found; found {sorted(parsed)}")
            out[s.id] = parsed[(number, kind)].sort_index()
        return out


PROVIDER = ArpProvider()

_RELEASE = Release(
    "monthly",
    months_after=2,
    day_of_month=5,
    time="00:00",
    zone="UTC",
    note=(
        "The site's news items for the month indices are dated 2026-10-01 (August) and 2026-11-02 (September), i.e. the "
        "1st-2nd of M+2 (read 2026-11-08). Day 5 is a conservative margin."
    ),
)


def _series(sid: str, key: str, unit: str, description: str) -> FuelSeries:
    return FuelSeries(
        id=sid,
        provider="arp",
        key=key,
        unit=unit,
        period="month",
        release=_RELEASE,
        # Age at release (day 5 of M+2) is ~36 days, up to ~65 before the next one.
        max_age=75,
        vintage="latest_revision",
        description=description,
        history="2011-01-01",
    )


SERIES: List[FuelSeries] = [
    _series("arp_pscmi1", "1:T", "PLN/t", "ARP PSCMI 1 steam coal price index, PLN/t"),
    _series("arp_pscmi2", "2:T", "PLN/t", "ARP PSCMI 2 steam coal price index, PLN/t"),
    _series("arp_pscmi1_gj", "1:Q", "PLN/GJ", "ARP PSCMI 1 steam coal price index, quality-adjusted, PLN/GJ"),
    _series("arp_pscmi2_gj", "2:Q", "PLN/GJ", "ARP PSCMI 2 steam coal price index, quality-adjusted, PLN/GJ"),
]
