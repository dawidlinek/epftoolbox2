---
paths:
  - "epftoolbox2/data/sources/ecmwf.py"
  - "epftoolbox2/data/sources/_ecmwf.py"
  - "epftoolbox2/data/sources/fuel.py"
  - "epftoolbox2/data/sources/_fuel/**"
  - "epftoolbox2/data/transformers/fuel_cost.py"
  - "tests/data/sources/test_ecmwf*.py"
  - "tests/data/sources/test_fuel*.py"
---

# Fuel and ECMWF sources

## Fuel source (`data/sources/fuel.py`, `data/sources/_fuel/`)
- One module per provider with its `SERIES` and `PROVIDER`; the catalogue (`_fuel/__init__.py`) and `spec.py` (`FuelSeries`, `Release`) are the only shared parts. `fetch` puts on every row of a local day D the newest observation released by `issue_time` on D: a release resolves a repeated or skipped wall time to the later instant, an issue to the earlier one (`localize(later=)`), so a doubt always makes a value later. `tests/data/sources/test_fuel_known.py` is the oracle over every series.
- Its rule is `published(issue_time, 0, timezone=market zone, day_zone=market zone)`: unshifted is right, a lead is late. A frame on another clock than the source's is refused by the information set (`_check_source_zone`).
- A provider's requests go through `_fuel/_http.Http.get`, a thin layer over `_http.request` whose errors are `FuelSourceError`, still marked unavailable for `on_failure="cache"`. A provider that catches an error to try something else (Yahoo's second host, MIBGAS's 404) must let `SourceTimeout` through. `ca_bundle` adds certificates; verification is never off.
- "Today" is `settled_now()` in every provider and in `_settled_until`. Unsettled: `_LATE_DAYS` (7) for every series, because a provider can be late and the row then holds the older value, and `revision_days` for a `latest_revision` one if that is longer.
- A release model may be made later freely; earlier only with first-seen times measured over weeks. There is no `ttf_front`: Yahoo has no daily history of `TTF=F` any more.
- `FuelCostTransformer.derived_columns()` (output to inputs) is what `InformationSet.with_source_rules` reads. Any transformer whose outputs are computed row by row from other columns can declare it; one that shifts, fills or aggregates must not.

## ECMWF source (`data/sources/ecmwf.py`, `data/sources/_ecmwf.py`)
- One run per local day D, no fallback: hourly leads from D at `run`:00 UTC, S2S leads from the newest run at least 48 h before that cutoff. The rule is `weather_cutoff(run, "9.0h")`, class `snapshot`, for every lead; a test decodes the run from each value over zones and both clock changes (`tests/data/sources/test_ecmwf.py`).
- `eccodes` and `ecmwf.datastores` (the `[ecmwf]` extra) are imported only when a run is downloaded or decoded. The ECDS client never retries itself (`maximum_tries=1`): `EcdsSession` sends its requests through `_http.request`, and results are downloaded through that session, not with the client's `download`.
- The wait for ECDS's queue is `_http.pause` on `SYSTEM` and ends with `SourceTimeout` before a refresh's deadline; the job stays in `store_dir/jobs.json`. Don't catch `SourceTimeout` in the poll loop.
- `settled_until` is the first row that may still change, taken before trailing empty rows are cut: a failed month at the end must not be cached as empty.
- A run ECDS lacks, has in part (`is_complete`) or has "no data" for is late for `LATE_GRACE` after its release: used as it is, unsettled, not stored. Only after that is it missing for good. A step a run lacks is NaN, never interpolated across.
