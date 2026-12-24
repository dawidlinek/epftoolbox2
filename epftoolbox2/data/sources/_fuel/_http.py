"""HTTP for FuelSource providers: the sources' `_http.request` with this source's counts, waits, messages and error."""

from __future__ import annotations

from typing import Any, Dict, Optional

import requests

from .._http import Retry, request, retry_after_seconds


class FuelSourceError(RuntimeError):
    """A FuelSource provider could not be read: refused, unreachable after retries, or an unexpected answer."""


def user_agent() -> str:
    try:
        from importlib.metadata import version

        return f"epftoolbox2/{version('epftoolbox2')} (research client)"
    except Exception:  # noqa: BLE001 - not installed as a distribution
        return "epftoolbox2 (research client)"


class _WithBundle:
    """`session` whose requests verify the server's certificate against the CA bundle at `bundle` (verification stays on)."""

    def __init__(self, session: Any, bundle: str):
        self._session = session
        self._bundle = bundle

    def get(self, url: str, **kwargs: Any) -> Any:
        return self._session.get(url, verify=self._bundle, **kwargs)


class Http:
    """GET with retries. `get` returns the `requests.Response` of a 200 answer; anything else raises
    `FuelSourceError`, so a failed download never becomes a silent gap. Inside a refresh it keeps to the refresh's
    deadline, timeout and retries, and raises `SourceTimeout` when no time is left (see `data.sources._http`)."""

    MAX_RETRIES = 4
    BACKOFF_SECONDS = 2.0
    MAX_WAIT_SECONDS = 60.0
    TIMEOUT = 60

    def __init__(self, session: Any, logger: Any):
        self.session = session
        self.logger = logger

    def get(
        self,
        url: str,
        label: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        ca_bundle: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """`url`'s answer. `ca_bundle` is a file of CA certificates to verify the server's with, for a site whose chain
        certifi's bundle doesn't complete."""

        def read(response: Any) -> Any:
            status = response.status_code
            if status == 200:
                return response
            error = f"HTTP {status} {getattr(response, 'reason', '') or ''}".strip()
            if status != 429 and status < 500:
                raise FuelSourceError(f"FuelSource: {label} failed with {error}")
            asked = (getattr(response, "headers", None) or {}).get("Retry-After")
            return Retry(error, wait=retry_after_seconds(asked), status=status)

        def log(attempt: int, retries: int, retry: Retry, wait: Optional[float]) -> None:
            if wait is not None:
                self.logger.warning(
                    f"FuelSource: {label}: {retry.error}; retrying in {wait:.0f} s ({attempt + 1}/{retries})"
                )

        def refuse(exc: requests.RequestException) -> FuelSourceError:
            return FuelSourceError(f"FuelSource: {label} failed: {exc}")

        def give_up(last: Retry, attempts: int) -> FuelSourceError:
            return FuelSourceError(f"FuelSource: {label} failed after {attempts} attempt(s): {last.error}")

        return request(
            self.session if ca_bundle is None else _WithBundle(self.session, ca_bundle),
            url,
            params=params,
            headers={"User-Agent": user_agent(), **(headers or {})},
            timeout=timeout or self.TIMEOUT,
            retries=self.MAX_RETRIES,
            backoff=self.BACKOFF_SECONDS,
            max_wait=self.MAX_WAIT_SECONDS,
            read=read,
            refuse=refuse,
            give_up=give_up,
            log=log,
            label=f"FuelSource: {label}",
        )
