"""HTTP for FuelSource providers: one session, retries on 429/5xx/network errors, clear errors otherwise."""

from __future__ import annotations

import time
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, Optional

import pandas as pd
import requests


class FuelSourceError(RuntimeError):
    """A FuelSource provider could not be read: refused, unreachable after retries, or an unexpected answer."""


def user_agent() -> str:
    try:
        from importlib.metadata import version

        return f"epftoolbox2/{version('epftoolbox2')} (research client)"
    except Exception:  # noqa: BLE001 - not installed as a distribution
        return "epftoolbox2 (research client)"


def _retry_after_seconds(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, (parsedate_to_datetime(value) - pd.Timestamp.now(tz="UTC")).total_seconds())
    except (TypeError, ValueError):
        return None


class Http:
    """GET with retries. `get` returns the `requests.Response` of a 200 answer; anything else raises
    `FuelSourceError`, so a failed download never becomes a silent gap."""

    MAX_RETRIES = 4
    BACKOFF_SECONDS = 2.0
    MAX_WAIT_SECONDS = 60.0
    TIMEOUT = 60

    def __init__(self, session: Any, logger: Any, sleep: Callable[[float], None] = time.sleep):
        self.session = session
        self.logger = logger
        self.sleep = sleep

    def get(
        self,
        url: str,
        label: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        verify: Any = True,
        timeout: Optional[float] = None,
    ) -> Any:
        merged = {"User-Agent": user_agent(), **(headers or {})}
        error = ""
        for attempt in range(self.MAX_RETRIES + 1):
            wait: Optional[float] = None
            try:
                kwargs: Dict[str, Any] = {"params": params, "headers": merged, "timeout": timeout or self.TIMEOUT}
                if verify is not True:
                    kwargs["verify"] = verify
                response = self.session.get(url, **kwargs)
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            except requests.RequestException as exc:
                raise FuelSourceError(f"FuelSource: {label} failed: {exc}") from None
            else:
                status = response.status_code
                if status == 200:
                    return response
                reason = getattr(response, "reason", "") or ""
                error = f"HTTP {status} {reason}".strip()
                if status != 429 and status < 500:
                    raise FuelSourceError(f"FuelSource: {label} failed with {error}")
                wait = _retry_after_seconds((getattr(response, "headers", None) or {}).get("Retry-After"))
            if attempt == self.MAX_RETRIES:
                break
            if wait is None:
                wait = self.BACKOFF_SECONDS * 2**attempt
            wait = min(wait, self.MAX_WAIT_SECONDS)
            self.logger.warning(
                f"FuelSource: {label}: {error}; retrying in {wait:.0f} s ({attempt + 1}/{self.MAX_RETRIES})"
            )
            self.sleep(wait)
        raise FuelSourceError(f"FuelSource: {label} failed after {self.MAX_RETRIES + 1} attempts: {error}")
