"""Providers and series of `FuelSource` (see `epftoolbox2.data.sources.fuel`).

Every provider module defines `PROVIDER` (a `Provider`) and `SERIES` (its `FuelSeries`). `CATALOGUE` maps each
series id to its series, `PROVIDERS` each provider name to its provider.
"""

from typing import Dict

from . import arp, ecb, eurostat, imf, instrat, mibgas, oil_bulletin, the, worldbank, yahoo
from ._http import FuelSourceError, Http
from .spec import FuelSeries, Provider, Release, as_known

_MODULES = (the, mibgas, yahoo, instrat, ecb, worldbank, imf, eurostat, arp, oil_bulletin)


def _build():
    catalogue: Dict[str, FuelSeries] = {}
    providers: Dict[str, Provider] = {}
    for module in _MODULES:
        provider = module.PROVIDER
        for series in module.SERIES:
            if series.id in catalogue:
                raise RuntimeError(f"FuelSource: series id {series.id!r} is defined twice")
            if series.provider != provider.name:
                raise RuntimeError(
                    f"FuelSource: series {series.id!r} names provider {series.provider!r}, not {provider.name!r}"
                )
            catalogue[series.id] = series
        if module.SERIES:
            providers[provider.name] = provider
    return catalogue, providers


CATALOGUE, PROVIDERS = _build()

__all__ = ["CATALOGUE", "PROVIDERS", "FuelSeries", "FuelSourceError", "Http", "Provider", "Release", "as_known"]
